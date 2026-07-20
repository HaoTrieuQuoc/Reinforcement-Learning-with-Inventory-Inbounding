"""Full retrain and terminal holdout for the calibrated weekly economics.

The calibration artifact freezes economics. Model selection uses separate
checkpoint-selection seeds, then the holdout is executed once. A dashboard
release is promoted atomically only when every agent passes every declared
profit/service gate against the seeded random baseline.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import config
from experiments import ablate_inventory_economics as ablation
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

AGENTS = ablation.AGENTS
CALIBRATION_TRAIN_SEEDS = ablation.CALIBRATION_TRAIN_SEEDS
CALIBRATION_VALIDATION_SEEDS = ablation.CALIBRATION_VALIDATION_SEEDS
FINAL_TRAIN_SEEDS = ablation.FINAL_TRAIN_SEEDS
CHECKPOINT_SELECTION_SEEDS = ablation.CHECKPOINT_SELECTION_SEEDS
LOCKED_HOLDOUT_SEEDS = ablation.LOCKED_HOLDOUT_SEEDS
NUM_WEEKS = ablation.NUM_WEEKS
SAC_EPISODES = 200
TABULAR_EPISODES = 100
REPO_ROOT = Path(__file__).resolve().parents[1]
ABLATION_PATH = REPO_ROOT / "outputs" / "economics_ablation.json"
RESULT_PATH = REPO_ROOT / "outputs" / "economics_retrain.json"
RELEASE_ACTOR_PATH = REPO_ROOT / "outputs" / "actor_economics.pth"
RELEASE_MANIFEST_PATH = REPO_ROOT / "outputs" / "economics_release.json"
REPORT_PATH = REPO_ROOT / "plans" / "inventory-economics-observability" / "comparison-report.md"
HISTORICAL_HASHES = {
    "outputs/actor.pth": "4d458a0aa62b66a264637a0f800b5ecc6b8875a8b40c82e5d9271903a5f1788e",
    "outputs/actor_margin.pth": "1ff4de93372d2e5fda862253f6be1c1930340673c70fe5abc67304cd4c2926cc",
    "outputs/phase1_diagnostic.json": "19fd9c1a70aa9f3a25fd0ad96ad403dda990b68f26974e4f170cc753c0159281",
    "outputs/phase1_margin_weight_ablation.json": "638c58eee6c69c7a6fbfc510b30728e5dd26bdf0146695cabaf0243eeeafe06f",
    "outputs/phase3_margin_retrain.json": "8cba7f9375f1f3ae4f6664ca4438358545bc301264087c3ffa1a421f0e3c5ed3",
}


def seed_roles():
    return {
        "calibration_training": CALIBRATION_TRAIN_SEEDS,
        "calibration_validation": CALIBRATION_VALIDATION_SEEDS,
        "final_training": FINAL_TRAIN_SEEDS,
        "checkpoint_selection": CHECKPOINT_SELECTION_SEEDS,
        "locked_holdout": LOCKED_HOLDOUT_SEEDS,
    }


def validate_seed_roles():
    flattened = [seed for seeds in seed_roles().values() for seed in seeds]
    if len(flattened) != len(set(flattened)):
        raise ValueError("all five seed roles must be disjoint")


def load_frozen_winner(path=ABLATION_PATH):
    path = Path(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    selection = artifact.get("selection", {})
    if artifact.get("schema_version") != 2 or selection.get("status") != "winner":
        raise ValueError("completed schema-v2 calibration winner is required")
    winner = {
        "shortage_penalty_rate": float(selection["shortage_penalty_rate"]),
        "margin_bonus_weight": float(selection["margin_bonus_weight"]),
        "annual_carrying_rate": float(artifact["storage_carrying_rate_annual"]),
        "ablation_artifact_sha256": _sha256(path),
    }
    if not all(np.isfinite(value) and value >= 0 for key, value in winner.items() if key != "ablation_artifact_sha256"):
        raise ValueError("frozen economics must be finite and nonnegative")
    return winner


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_historical_hashes():
    actual = {}
    for relative, expected in HISTORICAL_HASHES.items():
        path = REPO_ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f"immutable historical artifact missing: {relative}")
        digest = _sha256(path)
        if digest != expected:
            raise ValueError(f"immutable historical artifact changed: {relative}")
        actual[relative] = digest
    return actual


def validate_checkpoint(path):
    path = Path(path)
    state = torch.load(path, map_location="cpu")
    fc1 = state.get("fc1.weight")
    mean = state.get("mean.weight")
    if fc1 is None or mean is None or tuple(fc1.shape)[1] != 26 or tuple(mean.shape)[0] != 5:
        raise ValueError("checkpoint must use the WeeklyRetailEnv 26→5 architecture")
    return _sha256(path)


def economics_kwargs(winner):
    return {
        key: winner[key]
        for key in (
            "shortage_penalty_rate",
            "margin_bonus_weight",
            "annual_carrying_rate",
        )
    }


def _env(winner, seed):
    return WeeklyRetailEnv(
        HolidayDemandGenerator(seed=seed),
        **economics_kwargs(winner),
    )


def summarize(records):
    base = ablation.summarize_records(records)
    sums = {
        key: float(sum(record[key] for record in records))
        for key in ("revenue", "procurement", "storage", "shortage", "total_cost")
    }
    orders = np.asarray([record["order_qty"] for record in records], dtype=np.float64)
    return {
        **base,
        "profit_total": sums["revenue"] - sums["total_cost"],
        "contribution_after_holding_total": (
            sums["revenue"] - sums["procurement"] - sums["storage"]
        ),
        "revenue_total": sums["revenue"],
        "procurement_total": sums["procurement"],
        "storage_total": sums["storage"],
        "shortage_total": sums["shortage"],
        "total_cost_total": sums["total_cost"],
        "order_qty_pp_total": orders.sum(axis=0).tolist(),
    }


def evaluate(agent_name, agent, winner, seed):
    env = _env(winner, seed)
    if agent_name == "sac":
        records = ablation.run_52_weeks(
            env, lambda state: agent.select_action(state, deterministic=True)
        )
    else:
        records = ablation.run_52_weeks(env, lambda state: agent.act(state, train=False))
    return summarize(records)


def evaluate_random(winner, seed):
    env = _env(winner, seed)
    rng = np.random.default_rng(seed)
    records = ablation.run_52_weeks(
        env, lambda _state: rng.uniform(0, config.MAX_ORDER).astype(np.float32)
    )
    return summarize(records)


def fake_metric(profit=100.0, stockout=10.0, stockout_pp=None, orders=None):
    """Small metric factory shared by contract tests."""
    return {
        "reference_profit_total": float(profit),
        "stockout_units_total": float(stockout),
        "stockout_units_pp_total": list(stockout_pp or [2.0] * 5),
        "order_qty_pp_total": list(orders or [1.0] * 5),
        "weeks": NUM_WEEKS,
    }


def _assess_against_random(
    metric,
    baseline,
    profit_tolerance=0.0,
    stockout_tolerance=0.0,
    per_sku_stockout_tolerance=0.10,
):
    profit_floor = baseline["reference_profit_total"] - profit_tolerance * max(
        abs(baseline["reference_profit_total"]), 1.0
    )
    stockout_limit = baseline["stockout_units_total"] * (1.0 + stockout_tolerance)
    candidate_pp = np.asarray(metric["stockout_units_pp_total"])
    baseline_pp = np.asarray(baseline["stockout_units_pp_total"])
    pp_limit = baseline_pp + np.maximum(1.0, baseline_pp * per_sku_stockout_tolerance)
    result = {
        "profit_ok": bool(metric["reference_profit_total"] >= profit_floor),
        "aggregate_stockout_ok": bool(metric["stockout_units_total"] <= stockout_limit + 1e-9),
        "stockout_pp_ok": bool(np.all(candidate_pp <= pp_limit + 1e-9)),
        "nonzero_orders": bool(np.all(np.asarray(metric["order_qty_pp_total"]) > 0)),
    }
    result["pass"] = all(result.values())
    return result


def assess_release(results, baselines):
    agents = {}
    release_pass = True
    for agent_name in AGENTS:
        seeds = {}
        for seed, metric in results[agent_name].items():
            seeds[str(seed)] = _assess_against_random(metric, baselines[seed])
        agent_pass = all(value["pass"] for value in seeds.values())
        agents[agent_name] = {"pass": agent_pass, "seeds": seeds}
        release_pass = release_pass and agent_pass
    return {"pass": release_pass, "agents": agents}


def _selection_pass(metrics, baselines):
    # Selection rejects low-profit or aggregate-service regressions and caps
    # pathological SKU shifts. The terminal release gate remains strict (10%).
    return all(
        _assess_against_random(
            metrics[seed],
            baselines[seed],
            profit_tolerance=0.05,
            stockout_tolerance=0.10,
            per_sku_stockout_tolerance=1.0,
        )["pass"]
        for seed in CHECKPOINT_SELECTION_SEEDS
    )


def _train_candidate(agent_name, winner, train_seed, sac_episodes, tabular_episodes):
    if agent_name == "sac":
        return ablation._train_sac(winner, train_seed, sac_episodes)
    return ablation._train_tabular(agent_name, winner, train_seed, tabular_episodes)


def train_and_select(winner, sac_episodes=SAC_EPISODES, tabular_episodes=TABULAR_EPISODES):
    baselines = {seed: evaluate_random(winner, seed) for seed in CHECKPOINT_SELECTION_SEEDS}
    chosen = {}
    audit = {}
    for agent_name in AGENTS:
        candidates = []
        for train_seed in FINAL_TRAIN_SEEDS:
            print(f"training {agent_name} seed={train_seed}", flush=True)
            agent = _train_candidate(
                agent_name, winner, train_seed, sac_episodes, tabular_episodes
            )
            metrics = {
                seed: evaluate(agent_name, agent, winner, seed)
                for seed in CHECKPOINT_SELECTION_SEEDS
            }
            eligible = _selection_pass(metrics, baselines)
            score = float(np.mean([m["reference_profit_total"] for m in metrics.values()]))
            candidates.append({
                "train_seed": train_seed,
                "eligible": eligible,
                "score": score,
                "metrics": metrics,
                "agent": agent,
            })
        eligible = [candidate for candidate in candidates if candidate["eligible"]]
        if not eligible:
            raise RuntimeError(f"no {agent_name} checkpoint passed selection guardrails")
        winner_candidate = max(eligible, key=lambda candidate: (candidate["score"], -candidate["train_seed"]))
        chosen[agent_name] = winner_candidate["agent"]
        audit[agent_name] = {
            "selected_train_seed": winner_candidate["train_seed"],
            "candidates": [
                {key: value for key, value in candidate.items() if key != "agent"}
                for candidate in candidates
            ],
        }
    return chosen, audit, baselines


def run_terminal_holdouts(freeze_fn, holdout_fn, seeds=LOCKED_HOLDOUT_SEEDS):
    freeze_fn()
    for seed in seeds:
        holdout_fn(seed)


def assert_holdout_unconsumed(result_path=RESULT_PATH):
    path = Path(result_path)
    if not path.exists():
        return
    try:
        prior = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError("existing retrain ledger is corrupt; refusing holdout") from error
    if prior.get("holdout"):
        raise RuntimeError(
            f"terminal holdout already consumed by run {prior.get('run_id', 'unknown')}"
        )


def _write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def promote_release(source_actor, destination_actor, manifest_path, manifest):
    source_actor = Path(source_actor)
    destination_actor = Path(destination_actor)
    manifest_path = Path(manifest_path)
    if destination_actor.exists() or manifest_path.exists():
        raise FileExistsError("existing economics release will not be overwritten")
    destination_actor.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_actor.with_suffix(destination_actor.suffix + ".tmp")
    shutil.copyfile(source_actor, temporary)
    os.replace(temporary, destination_actor)
    try:
        _write_json_atomic(manifest_path, manifest)
    except Exception:
        destination_actor.unlink(missing_ok=True)
        raise


def _jsonable_seed_metrics(metrics):
    return {str(seed): value for seed, value in metrics.items()}


def _write_report(result):
    def distribution(values, key):
        data = np.asarray([value[key] for value in values], dtype=np.float64)
        return f"{data.mean():,.1f} ± {data.std():,.1f} [{data.min():,.1f}, {data.max():,.1f}]"

    lines = [
        "# Inventory Economics Retrain Comparison",
        "",
        f"- Run: `{result['run_id']}`",
        f"- Economics: shortage `{result['winner']['shortage_penalty_rate']:.2f}`, margin `{result['winner']['margin_bonus_weight']:.4f}`",
        f"- Release gate: **{'PASS' if result['release']['pass'] else 'FAIL'}**",
        "- Period: exactly 52 weeks (364 days) per seed.",
        "- Holdout is terminal; its results were not used for tuning.",
        "",
        "| Agent | Reference profit mean ± std [range] | Stockout mean ± std [range] | Utilization mean ± std [range] | Clip rate mean ± std [range] | Gate |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for agent_name in AGENTS:
        values = list(result["holdout"][agent_name].values())
        lines.append(
            f"| {agent_name} | {distribution(values, 'reference_profit_total')} | "
            f"{distribution(values, 'stockout_units_total')} | "
            f"{distribution(values, 'utilization_pct_mean')}% | "
            f"{distribution(values, 'footprint_clip_rate_pct')}% | "
            f"{'PASS' if result['release']['agents'][agent_name]['pass'] else 'FAIL'} |"
        )
    random_values = list(result["holdout_random_baseline"].values())
    lines.append(
        f"| random baseline | {distribution(random_values, 'reference_profit_total')} | "
        f"{distribution(random_values, 'stockout_units_total')} | "
        f"{distribution(random_values, 'utilization_pct_mean')}% | "
        f"{distribution(random_values, 'footprint_clip_rate_pct')}% | reference |"
    )
    lines.extend([
        "",
        "## Mean 52-week financial components",
        "",
        "| Agent | Revenue | Procurement | Storage | Shortage | Total cost | Contribution after holding |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for agent_name in AGENTS:
        values = list(result["holdout"][agent_name].values())
        mean = lambda key: float(np.mean([value[key] for value in values]))
        lines.append(
            f"| {agent_name} | {mean('revenue_total'):,.0f} | {mean('procurement_total'):,.0f} | "
            f"{mean('storage_total'):,.0f} | {mean('shortage_total'):,.0f} | "
            f"{mean('total_cost_total'):,.0f} | {mean('contribution_after_holding_total'):,.0f} |"
        )
    lines.extend([
        "",
        "## Mean holdout stockout and orders by SKU",
        "",
        "| Agent | SKU | Stockout units | Random stockout | Ordered units |",
        "|---|---|---:|---:|---:|",
    ])
    random_stockout = np.mean(
        [value["stockout_units_pp_total"] for value in random_values], axis=0
    )
    for agent_name in AGENTS:
        values = list(result["holdout"][agent_name].values())
        stockout = np.mean(
            [value["stockout_units_pp_total"] for value in values], axis=0
        )
        orders = np.mean([value["order_qty_pp_total"] for value in values], axis=0)
        for index, product in enumerate(ablation.PRODUCT_LABELS):
            lines.append(
                f"| {agent_name} | {product} | {stockout[index]:,.1f} | "
                f"{random_stockout[index]:,.1f} | {orders[index]:,.1f} |"
            )
    lines.extend([
        "",
        "## Per-seed aggregate gate audit",
        "",
        "| Agent | Seed | Profit actual | Profit minimum | Stockout actual | Stockout maximum | Utilization | Clip rate | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for agent_name in AGENTS:
        for seed in map(str, LOCKED_HOLDOUT_SEEDS):
            metric = result["holdout"][agent_name][seed]
            baseline = result["holdout_random_baseline"][seed]
            gate = result["release"]["agents"][agent_name]["seeds"][seed]
            lines.append(
                f"| {agent_name} | {seed} | {metric['reference_profit_total']:,.0f} | "
                f"{baseline['reference_profit_total']:,.0f} | {metric['stockout_units_total']:,.0f} | "
                f"{baseline['stockout_units_total']:,.0f} | {metric['utilization_pct_mean']:.1f}% | "
                f"{metric['footprint_clip_rate_pct']:.1f}% | {'PASS' if gate['pass'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Per-seed, per-SKU stockout audit",
        "",
        "The strict limit is random stockout + max(1 unit, 10% of random stockout).",
        "",
        "| Agent | Seed | SKU | Actual | Limit | Ordered | Gate |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ])
    for agent_name in AGENTS:
        for seed in map(str, LOCKED_HOLDOUT_SEEDS):
            metric = result["holdout"][agent_name][seed]
            baseline = result["holdout_random_baseline"][seed]
            for index, product in enumerate(ablation.PRODUCT_LABELS):
                baseline_value = baseline["stockout_units_pp_total"][index]
                limit = baseline_value + max(1.0, baseline_value * 0.10)
                actual = metric["stockout_units_pp_total"][index]
                lines.append(
                    f"| {agent_name} | {seed} | {product} | {actual:,.0f} | "
                    f"{limit:,.1f} | {metric['order_qty_pp_total'][index]:,.0f} | "
                    f"{'PASS' if actual <= limit + 1e-9 else 'FAIL'} |"
                )
    lines.extend(["", "## Machine-readable gate result", "", "```json", json.dumps(result["release"], ensure_ascii=False, indent=2), "```", ""])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run(sac_episodes=SAC_EPISODES, tabular_episodes=TABULAR_EPISODES):
    start = time.time()
    assert_holdout_unconsumed()
    validate_seed_roles()
    before_hashes = verify_historical_hashes()
    winner = load_frozen_winner()
    chosen, selection, selection_baselines = train_and_select(
        winner, sac_episodes=sac_episodes, tabular_episodes=tabular_episodes
    )
    run_id = time.strftime("%Y%m%dT%H%M%S")
    run_dir = REPO_ROOT / "outputs" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_actor = run_dir / "actor.pth"
    holdout = {agent: {} for agent in AGENTS}
    random_holdout = {}

    def freeze():
        torch.save(chosen["sac"].actor.state_dict(), run_actor)
        validate_checkpoint(run_actor)

    def evaluate_seed(seed):
        random_holdout[seed] = evaluate_random(winner, seed)
        for agent_name in AGENTS:
            holdout[agent_name][seed] = evaluate(agent_name, chosen[agent_name], winner, seed)

    run_terminal_holdouts(freeze, evaluate_seed)
    release = assess_release(holdout, random_holdout)
    checkpoint_hash = validate_checkpoint(run_actor)
    result = {
        "schema_version": 1,
        "status": "complete",
        "run_id": run_id,
        "winner": winner,
        "ablation_artifact_sha256": winner["ablation_artifact_sha256"],
        "episodes": {"sac": sac_episodes, "tabular": tabular_episodes},
        "seed_roles": {key: list(value) for key, value in seed_roles().items()},
        "selection": selection,
        "selection_random_baseline": _jsonable_seed_metrics(selection_baselines),
        "checkpoint": {"run_scoped_path": str(run_actor.relative_to(REPO_ROOT)), "sha256": checkpoint_hash, "state_dim": 26, "action_dim": 5},
        "holdout": {agent: _jsonable_seed_metrics(values) for agent, values in holdout.items()},
        "holdout_random_baseline": _jsonable_seed_metrics(random_holdout),
        "release": release,
        "historical_hashes_before": before_hashes,
        "historical_hashes_after": verify_historical_hashes(),
        "elapsed_seconds": time.time() - start,
    }
    manifest = {
        "schema_version": 1,
        "status": "released",
        "run_id": run_id,
        "checkpoint": {"path": "outputs/actor_economics.pth", "sha256": checkpoint_hash, "state_dim": 26, "action_dim": 5},
        "effective_economics": economics_kwargs(winner),
        "source_artifact": "outputs/economics_retrain.json",
    }
    if release["pass"]:
        promote_release(run_actor, RELEASE_ACTOR_PATH, RELEASE_MANIFEST_PATH, manifest)
        result["promotion"] = {"status": "released", "manifest": "outputs/economics_release.json"}
    else:
        result["promotion"] = {"status": "report_only", "reason": "one or more terminal holdout guardrails failed"}
    _write_json_atomic(RESULT_PATH, result)
    _write_report(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sac-episodes", type=int, default=SAC_EPISODES)
    parser.add_argument("--tabular-episodes", type=int, default=TABULAR_EPISODES)
    args = parser.parse_args()
    if args.sac_episodes < SAC_EPISODES or args.tabular_episodes < TABULAR_EPISODES:
        raise ValueError("full retrain requires SAC>=200 and tabular>=100 episodes")
    result = run(args.sac_episodes, args.tabular_episodes)
    print(json.dumps({"release": result["release"]["pass"], "promotion": result["promotion"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
