"""Validation-only joint calibration for weekly inventory economics.

This module never reads or evaluates the locked holdout seeds. Candidate
shortage rates affect training, but ranking uses profit recomputed under one
fixed 10% reference rate so a lower penalty cannot win mechanically.
"""

import argparse
import hashlib
import itertools
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import config
from agent.q_learning import QLearningAgent
from agent.replay_buffer import ReplayBuffer
from agent.sac_alphalr import SACAlphaLR
from agent.sarsa import SARSAAgent
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

SHORTAGE_RATES = (0.05, 0.10, 0.20)
MARGIN_WEIGHTS = (0.0, 0.0148, 0.0296)
AGENTS = ("sac", "q_learning", "sarsa")
CALIBRATION_TRAIN_SEEDS = (1101, 1102, 1103)
CALIBRATION_VALIDATION_SEEDS = (2101, 2102, 2103)
FINAL_TRAIN_SEEDS = (4101, 4102, 4103)
CHECKPOINT_SELECTION_SEEDS = (5101, 5102, 5103)
LOCKED_HOLDOUT_SEEDS = (42, 2026, 4242)
REFERENCE_SHORTAGE_RATE = 0.10
NUM_WEEKS = 52
SAC_EPISODES = 50
TABULAR_EPISODES = 100
ARTIFACT_PATH = "outputs/economics_ablation.json"
PRODUCT_LABELS = ("iPhone", "iPad", "MacBook", "Apple Watch", "AirPods")
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = (REPO_ROOT / "outputs").resolve()


def parameter_grid():
    return [
        {"shortage_penalty_rate": shortage, "margin_bonus_weight": margin}
        for shortage, margin in itertools.product(SHORTAGE_RATES, MARGIN_WEIGHTS)
    ]


def validate_seed_roles():
    roles = (
        CALIBRATION_TRAIN_SEEDS,
        CALIBRATION_VALIDATION_SEEDS,
        FINAL_TRAIN_SEEDS,
        CHECKPOINT_SELECTION_SEEDS,
        LOCKED_HOLDOUT_SEEDS,
    )
    flattened = [seed for role in roles for seed in role]
    if len(flattened) != len(set(flattened)):
        raise ValueError("training, validation, checkpoint, and holdout seeds must be disjoint")


def calibration_requests():
    return [
        {
            **cell,
            "agent": agent,
            "train_seed": train_seed,
            "validation_seed": validation_seed,
        }
        for cell in parameter_grid()
        for agent in AGENTS
        for train_seed in CALIBRATION_TRAIN_SEEDS
        for validation_seed in CALIBRATION_VALIDATION_SEEDS
    ]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def economics_kwargs(cell):
    return {
        "shortage_penalty_rate": cell["shortage_penalty_rate"],
        "annual_carrying_rate": config.INVENTORY_CARRYING_RATE_ANNUAL,
        "margin_bonus_weight": cell["margin_bonus_weight"],
    }


def run_52_weeks(env, act_fn):
    state = env.reset()
    records = []
    done = False
    while not done and len(records) < NUM_WEEKS:
        action = act_fn(state)
        state, _reward, done, info = env.step(action)
        records.append(info)
    if len(records) != NUM_WEEKS:
        raise ValueError(f"expected exactly 52 weekly records, got {len(records)}")
    return records


def summarize_records(records, purchase_cost=None):
    if len(records) != NUM_WEEKS:
        raise ValueError(f"expected exactly 52 weekly records, got {len(records)}")
    purchase = np.asarray(config.PURCHASE_COST if purchase_cost is None else purchase_cost)
    stockout_pp_weekly = np.asarray([record["stockout_units_pp"] for record in records])
    orders = np.asarray([record["order_qty"] for record in records])
    reference_shortage = stockout_pp_weekly @ (purchase * REFERENCE_SHORTAGE_RATE)
    reference_profit = np.asarray([
        record["revenue"] - record["procurement"] - record["storage"]
        for record in records
    ]) - reference_shortage
    candidate_profit = np.asarray([
        record["revenue"] - record["total_cost"] for record in records
    ])
    utilization = np.asarray([record["retail_m2_pct"] for record in records])
    return {
        "weeks": NUM_WEEKS,
        "reference_profit_mean": float(reference_profit.mean()),
        "reference_profit_total": float(reference_profit.sum()),
        "candidate_profit_mean": float(candidate_profit.mean()),
        "candidate_profit_total": float(candidate_profit.sum()),
        "stockout_units_mean": float(stockout_pp_weekly.sum(axis=1).mean()),
        "stockout_units_total": float(stockout_pp_weekly.sum()),
        "stockout_units_pp_mean": stockout_pp_weekly.mean(axis=0).tolist(),
        "stockout_units_pp_total": stockout_pp_weekly.sum(axis=0).tolist(),
        "mean_order_qty_pp": orders.mean(axis=0).tolist(),
        "utilization_pct_mean": float(utilization.mean()),
        "footprint_clip_rate_pct": float(
            np.mean([record["order_clipped_by_footprint"] for record in records]) * 100
        ),
    }


def _aggregate(summaries):
    scalars = (
        "reference_profit_mean",
        "reference_profit_total",
        "candidate_profit_mean",
        "candidate_profit_total",
        "stockout_units_mean",
        "stockout_units_total",
        "utilization_pct_mean",
        "footprint_clip_rate_pct",
    )
    arrays = (
        "stockout_units_pp_mean",
        "stockout_units_pp_total",
        "mean_order_qty_pp",
    )
    result = {"runs": len(summaries), "weeks": NUM_WEEKS}
    for key in scalars:
        if key not in summaries[0]:
            continue
        values = np.asarray([summary[key] for summary in summaries], dtype=np.float64)
        result[key] = float(values.mean())
        result[f"{key}_median"] = float(np.median(values))
        result[f"{key}_std"] = float(values.std())
    for key in arrays:
        if key not in summaries[0]:
            continue
        values = np.asarray([summary[key] for summary in summaries], dtype=np.float64)
        result[key] = values.mean(axis=0).tolist()
        result[f"{key}_median"] = np.median(values, axis=0).tolist()
        result[f"{key}_std"] = values.std(axis=0).tolist()
    return result


def _assess_metrics(metrics, baseline):
    profit_floor = baseline["reference_profit_mean"] - 0.01 * max(
        abs(baseline["reference_profit_mean"]), 1.0
    )
    profit_ok = metrics["reference_profit_mean"] >= profit_floor
    aggregate_stockout_ok = (
        metrics["stockout_units_mean"] <= baseline["stockout_units_mean"] + 1e-9
    )
    candidate_pp = np.asarray(metrics["stockout_units_pp_mean"])
    baseline_pp = np.asarray(baseline["stockout_units_pp_mean"])
    pp_limit = baseline_pp + np.maximum(1.0, baseline_pp * 0.10)
    stockout_pp_ok = bool(np.all(candidate_pp <= pp_limit + 1e-9))
    nonzero_orders = bool(np.all(np.asarray(metrics["mean_order_qty_pp"]) > 0))
    delta_pct = (
        (metrics["reference_profit_mean"] - baseline["reference_profit_mean"])
        / max(abs(baseline["reference_profit_mean"]), 1.0)
        * 100.0
    )
    return {
        "profit_ok": bool(profit_ok),
        "aggregate_stockout_ok": bool(aggregate_stockout_ok),
        "stockout_pp_ok": stockout_pp_ok,
        "nonzero_orders": nonzero_orders,
        "reference_profit_delta_pct": float(delta_pct),
        "pass": bool(profit_ok and aggregate_stockout_ok and stockout_pp_ok and nonzero_orders),
    }


def _index_runs(agent_result):
    return {
        (run["train_seed"], run["validation_seed"]): run
        for run in agent_result["runs"]
    }


def assess_candidate(candidate, control):
    per_agent = {}
    deltas = []
    eligible = True
    for agent in AGENTS:
        candidate_runs = _index_runs(candidate["agents"][agent])
        control_runs = _index_runs(control["agents"][agent])
        if candidate_runs.keys() != control_runs.keys():
            raise ValueError(f"unpaired validation runs for {agent}")
        pairs = []
        for pair in sorted(candidate_runs):
            candidate_run = candidate_runs[pair]
            control_run = control_runs[pair]
            assessment = _assess_metrics(candidate_run["metrics"], control_run["metrics"])
            pairs.append({
                "train_seed": pair[0],
                "validation_seed": pair[1],
                **assessment,
            })
            deltas.append(assessment["reference_profit_delta_pct"])
        all_pairs_pass = all(pair["pass"] for pair in pairs)
        per_agent[agent] = {
            "all_pairs_pass": all_pairs_pass,
            "pairs": pairs,
            "worst_pair_reference_profit_delta_pct": float(
                min(pair["reference_profit_delta_pct"] for pair in pairs)
            ),
            "mean_pair_reference_profit_delta_pct": float(
                np.mean([pair["reference_profit_delta_pct"] for pair in pairs])
            ),
        }
        eligible = eligible and all_pairs_pass
    return {
        **{key: value for key, value in candidate.items() if key != "agents"},
        "metrics": candidate["agents"],
        "agents": per_agent,
        "eligible": bool(eligible),
        "guardrails": per_agent,
        "control": {
            "shortage_penalty_rate": control["shortage_penalty_rate"],
            "margin_bonus_weight": control["margin_bonus_weight"],
        },
        "worst_agent_reference_profit_delta_pct": float(min(deltas)),
        "mean_reference_profit_delta_pct": float(np.mean(deltas)),
    }


def assess_cells(cells):
    controls = {
        cell["shortage_penalty_rate"]: cell
        for cell in cells
        if cell["margin_bonus_weight"] == 0.0
    }
    missing = set(SHORTAGE_RATES).intersection(
        {cell["shortage_penalty_rate"] for cell in cells}
    ) - controls.keys()
    if missing:
        raise ValueError(f"missing zero-margin controls for shortage rates: {sorted(missing)}")
    return [assess_candidate(cell, controls[cell["shortage_penalty_rate"]]) for cell in cells]


def select_winner(assessments):
    eligible = [item for item in assessments if item["eligible"]]
    if not eligible:
        return {"status": "no_winner"}
    winner = max(
        eligible,
        key=lambda item: (
            item["worst_agent_reference_profit_delta_pct"],
            item["mean_reference_profit_delta_pct"],
            -abs(item["shortage_penalty_rate"] - REFERENCE_SHORTAGE_RATE),
            -item["margin_bonus_weight"],
        ),
    )
    return {
        "status": "winner",
        "shortage_penalty_rate": winner["shortage_penalty_rate"],
        "margin_bonus_weight": winner["margin_bonus_weight"],
        "worst_agent_reference_profit_delta_pct": winner[
            "worst_agent_reference_profit_delta_pct"
        ],
        "mean_reference_profit_delta_pct": winner["mean_reference_profit_delta_pct"],
    }


def _train_tabular(agent_name, cell, seed, episodes):
    seed_everything(seed)
    env = WeeklyRetailEnv(
        HolidayDemandGenerator(seed=seed), **economics_kwargs(cell)
    )
    agent = QLearningAgent() if agent_name == "q_learning" else SARSAAgent()
    agent.train_episode(env, episodes=episodes)
    return agent


def _train_sac(cell, seed, episodes):
    seed_everything(seed)
    env = WeeklyRetailEnv(
        HolidayDemandGenerator(seed=seed), **economics_kwargs(cell)
    )
    state_dim = len(env.reset())
    agent = SACAlphaLR(state_dim, config.NUM_PRODUCTS, config.MAX_ORDER, "cpu")
    buffer = ReplayBuffer(state_dim, config.NUM_PRODUCTS, capacity=100_000)
    batch_size = 256
    for episode in range(episodes):
        warmup = episode < min(10, episodes)
        state = env.reset()
        transitions = 0
        done = False
        while not done and transitions < NUM_WEEKS:
            action = (
                np.random.uniform(0, config.MAX_ORDER).astype(np.float32)
                if warmup
                else agent.select_action(state, deterministic=False)
            )
            next_state, reward, done, _info = env.step(action)
            buffer.add(state, action, reward, next_state, done)
            state = next_state
            transitions += 1
        if not warmup and len(buffer) >= batch_size:
            for _ in range(transitions):
                agent.train(buffer, batch_size)
    agent.actor.eval()
    return agent


def _evaluate_agent(agent_name, agent, cell, seed):
    env = WeeklyRetailEnv(
        HolidayDemandGenerator(seed=seed), **economics_kwargs(cell)
    )
    if agent_name == "sac":
        records = run_52_weeks(
            env, lambda state: agent.select_action(state, deterministic=True)
        )
    else:
        records = run_52_weeks(env, lambda state: agent.act(state, train=False))
    return summarize_records(records)


def _git_context():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        diff = subprocess.run(
            ["git", "diff", "--binary"], capture_output=True, check=True
        ).stdout
        dirty_files = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        return {
            "commit": commit,
            "dirty": dirty,
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "dirty_files": dirty_files,
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_full_calibration(
    sac_episodes=SAC_EPISODES,
    tabular_episodes=TABULAR_EPISODES,
    run_pair=None,
):
    validate_seed_roles()
    cells = []
    for cell_index, cell in enumerate(parameter_grid(), start=1):
        print(
            f"[cell {cell_index}/9] shortage={cell['shortage_penalty_rate']:.2f}, "
            f"margin={cell['margin_bonus_weight']:.4f}",
            flush=True,
        )
        cell_result = {**cell, "agents": {}}
        for agent_name in AGENTS:
            runs = []
            for train_seed in CALIBRATION_TRAIN_SEEDS:
                agent = None
                if run_pair is None:
                    if agent_name == "sac":
                        agent = _train_sac(cell, train_seed, sac_episodes)
                    else:
                        agent = _train_tabular(
                            agent_name, cell, train_seed, tabular_episodes
                        )
                for validation_seed in CALIBRATION_VALIDATION_SEEDS:
                    summary = (
                        run_pair(agent_name, cell, train_seed, validation_seed)
                        if run_pair is not None
                        else _evaluate_agent(agent_name, agent, cell, validation_seed)
                    )
                    if summary.get("weeks") != NUM_WEEKS:
                        raise ValueError("every calibration run must contain exactly 52 weeks")
                    runs.append({
                        "train_seed": train_seed,
                        "validation_seed": validation_seed,
                        "weeks": NUM_WEEKS,
                        "metrics": summary,
                    })
            cell_result["agents"][agent_name] = {
                "runs": runs,
                "aggregate": _aggregate([run["metrics"] for run in runs]),
            }
            print(f"  {agent_name}: done ({len(runs)} validation runs)", flush=True)
        cells.append(cell_result)

    assessments = assess_cells(cells)
    return {
        "schema_version": 2,
        "status": "complete",
        "products": list(PRODUCT_LABELS),
        "reference_shortage_rate": REFERENCE_SHORTAGE_RATE,
        "storage_carrying_rate_annual": config.INVENTORY_CARRYING_RATE_ANNUAL,
        "sac_episodes": sac_episodes,
        "tabular_episodes": tabular_episodes,
        "seed_roles": {
            "calibration_training": list(CALIBRATION_TRAIN_SEEDS),
            "calibration_validation": list(CALIBRATION_VALIDATION_SEEDS),
            "final_training_not_run": list(FINAL_TRAIN_SEEDS),
            "checkpoint_selection_not_run": list(CHECKPOINT_SELECTION_SEEDS),
            "locked_holdout_not_run": list(LOCKED_HOLDOUT_SEEDS),
        },
        "git": _git_context(),
        "cells": assessments,
        "selection": select_winner(assessments),
    }


def reassess_existing(artifact):
    """Re-run selection from stored metrics without training or holdout use."""
    if artifact.get("schema_version") != 2:
        raise ValueError("schema v1 lacks paired runs; rerun calibration")
    cells = [
        {
            "shortage_penalty_rate": cell["shortage_penalty_rate"],
            "margin_bonus_weight": cell["margin_bonus_weight"],
            "agents": cell["metrics"],
        }
        for cell in artifact["cells"]
    ]
    artifact["cells"] = assess_cells(cells)
    artifact["selection"] = select_winner(artifact["cells"])
    return artifact


def validate_output_path(output):
    path = (REPO_ROOT / output).resolve() if not Path(output).is_absolute() else Path(output).resolve()
    if path.parent != OUTPUTS_ROOT or path.suffix != ".json" or not path.name.startswith("economics_"):
        raise ValueError("ablation output must be outputs/economics_*.json")
    return path


def _write_json_atomic(path, artifact):
    path = validate_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sac-episodes", type=int, default=SAC_EPISODES)
    parser.add_argument("--tabular-episodes", type=int, default=TABULAR_EPISODES)
    parser.add_argument("--output", default=ARTIFACT_PATH)
    parser.add_argument(
        "--reassess",
        action="store_true",
        help="Re-run guardrails/selection from an existing output without training",
    )
    args = parser.parse_args()
    output_path = validate_output_path(args.output)
    start = time.time()
    if args.reassess:
        with open(output_path, "r", encoding="utf-8") as file:
            artifact = json.load(file)
        artifact = reassess_existing(artifact)
    else:
        artifact = run_full_calibration(args.sac_episodes, args.tabular_episodes)
    elapsed = time.time() - start
    if args.reassess:
        artifact["reassessment_elapsed_seconds"] = elapsed
    else:
        artifact["elapsed_seconds"] = elapsed
    _write_json_atomic(output_path, artifact)
    print(json.dumps(artifact["selection"], ensure_ascii=False, indent=2))
    print(f"Wrote {output_path} in {artifact['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
