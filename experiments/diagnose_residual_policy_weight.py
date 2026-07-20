"""Select the residual SAC weight on fresh validation seeds.

The Actor checkpoint is frozen. This diagnostic changes only how much of its
continuous action is blended with the empirically feasible coverage-1.2
baseline, under the unchanged fixed 25 m² environment.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

import config
from agent.sac_alphalr import SACAlphaLR
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

WEIGHTS = (0.0, 0.05, 0.075, 0.10, 0.20)
VALIDATION_SEEDS = (7601, 7602, 7603, 7604, 7605)
NUM_WEEKS = 52
ACTOR_PATH = Path("outputs/actor_service.pth")
OUTPUT_PATH = Path("outputs/service_residual_weight_ablation.json")


def summarize(records):
    demand = np.sum([record["demand_units_pp"] for record in records], axis=0)
    sold = np.sum([record["sold_units_pp"] for record in records], axis=0)
    shortage = np.asarray([record["stockout_units"] for record in records])
    inventory_days = np.asarray([record["inventory_days_pp"] for record in records])
    return {
        "fill_rate_total": float(sold.sum() / demand.sum()),
        "fill_rate_pp": (sold / demand).tolist(),
        "stockout_weekly_mean": float(shortage.mean()),
        "stockout_weekly_p95": float(np.percentile(shortage, 95)),
        "stockout_weekly_max": float(shortage.max()),
        "weeks_above_30": int(np.sum(shortage > config.WEEKLY_STOCKOUT_TARGET_UNITS)),
        "mean_end_inventory_days": float(inventory_days.mean()),
        "profit_total": float(sum(r["revenue"] - r["total_cost"] for r in records)),
    }


def aggregate(runs):
    return {
        "fill_rate_total": float(np.mean([run["fill_rate_total"] for run in runs])),
        "fill_rate_pp": np.mean([run["fill_rate_pp"] for run in runs], axis=0).tolist(),
        "stockout_weekly_mean": float(np.mean([run["stockout_weekly_mean"] for run in runs])),
        "stockout_weekly_p95": float(np.mean([run["stockout_weekly_p95"] for run in runs])),
        "stockout_weekly_max": float(np.max([run["stockout_weekly_max"] for run in runs])),
        "weeks_above_30": float(np.mean([run["weeks_above_30"] for run in runs])),
        "mean_end_inventory_days": float(np.mean([run["mean_end_inventory_days"] for run in runs])),
        "profit_total": float(np.mean([run["profit_total"] for run in runs])),
    }


def eligible(candidate):
    return (
        candidate["fill_rate_total"] >= config.TARGET_FILL_RATE
        and min(candidate["fill_rate_pp"]) >= config.WARNING_FILL_RATE
        and candidate["stockout_weekly_mean"] <= config.WEEKLY_STOCKOUT_TARGET_UNITS
        and candidate["mean_end_inventory_days"] <= config.TARGET_MAX_END_INVENTORY_DAYS
    )


def run(output_path=OUTPUT_PATH):
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=VALIDATION_SEEDS[0]))
    agent = SACAlphaLR(26, 5, config.MAX_ORDER, "cpu", service_projection=True)
    agent.actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
    agent.actor.eval()
    original_weight = config.SAC_RESIDUAL_POLICY_WEIGHT
    candidates = []
    try:
        for weight in WEIGHTS:
            config.SAC_RESIDUAL_POLICY_WEIGHT = weight
            runs = []
            for seed in VALIDATION_SEEDS:
                env = WeeklyRetailEnv(HolidayDemandGenerator(seed=seed))
                state = env.reset()
                records = []
                done = False
                while not done and len(records) < NUM_WEEKS:
                    action = agent.select_action(state, deterministic=True)
                    state, _, done, info = env.step(action)
                    records.append(info)
                runs.append(summarize(records))
            metrics = aggregate(runs)
            candidates.append({
                "residual_policy_weight": weight,
                "eligible": eligible(metrics),
                **metrics,
                "seed_runs": runs,
            })
    finally:
        config.SAC_RESIDUAL_POLICY_WEIGHT = original_weight

    pool = [candidate for candidate in candidates if candidate["eligible"]]
    if not pool:
        raise RuntimeError("no residual weight passed the fixed service/inventory gates")
    selected = max(
        pool,
        key=lambda candidate: (
            candidate["profit_total"],
            -candidate["mean_end_inventory_days"],
            -candidate["residual_policy_weight"],
        ),
    )
    artifact = {
        "schema_version": 1,
        "purpose": "residual_sac_weight_selection_under_fixed_25m2",
        "actor_path": str(ACTOR_PATH),
        "coverage_factor": config.SERVICE_COVERAGE_FACTOR,
        "validation_seeds": list(VALIDATION_SEEDS),
        "targets": {
            "fill_rate_total": config.TARGET_FILL_RATE,
            "minimum_fill_rate_per_product": config.WARNING_FILL_RATE,
            "weekly_stockout_mean": config.WEEKLY_STOCKOUT_TARGET_UNITS,
            "mean_end_inventory_days": config.TARGET_MAX_END_INVENTORY_DAYS,
        },
        "candidates": candidates,
        "selected": {key: value for key, value in selected.items() if key != "seed_runs"},
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=output_path.parent, prefix=".residual-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, output_path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return artifact


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["selected"], ensure_ascii=False, indent=2))
