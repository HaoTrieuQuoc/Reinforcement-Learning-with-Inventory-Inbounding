"""Measure the service/inventory frontier under the fixed 25 m² constraint.

This is a diagnostic baseline, not a replacement RL policy. It sweeps a simple
order-up-to rule so a later reward change has an evidence-based target: achieve
high fill rate without carrying excessive end-of-week inventory.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

import config
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import RETAIL_STORE_AREA_M2, WeeklyRetailEnv

FIXED_RETAIL_STORE_AREA_M2 = float(RETAIL_STORE_AREA_M2)
COVERAGE_FACTORS = (0.8, 1.0, 1.2, 1.4, 1.6)
DIAGNOSTIC_SEEDS = (6201, 6202, 6203, 6204, 6205)
NUM_WEEKS = 52
DEFAULT_OUTPUT = Path("outputs/service_inventory_frontier.json")


def order_up_to_action(state: np.ndarray, coverage_factor: float) -> np.ndarray:
    """Split the forecast gap across both scheduled weekly deliveries."""
    state = np.asarray(state, dtype=np.float64)
    inventory = state[: config.NUM_PRODUCTS] * config.MAX_CAPACITY
    weekly_forecast = state[
        config.NUM_PRODUCTS : config.NUM_PRODUCTS * 2
    ] * 100.0
    return np.clip(
        (weekly_forecast * float(coverage_factor) - inventory)
        / len(config.RETAIL_REPLENISHMENT_DAYS),
        0,
        config.MAX_ORDER,
    ).astype(np.float32)


def summarize_frontier_records(records: list[dict]) -> dict:
    """Aggregate reconciled weekly service, inventory, capacity and profit."""
    if not records:
        raise ValueError("records must contain at least one week")
    demand = np.sum([record["demand_units_pp"] for record in records], axis=0)
    sold = np.sum([record["sold_units_pp"] for record in records], axis=0)
    shortage = np.sum([record["stockout_units_pp"] for record in records], axis=0)
    if not np.allclose(demand, sold + shortage):
        raise ValueError("demand must reconcile to sold plus stockout units")
    fill_rate_pp = np.divide(
        sold, demand, out=np.ones_like(sold, dtype=np.float64), where=demand > 0
    )
    inventory_days = np.asarray(
        [record["inventory_days_pp"] for record in records], dtype=np.float64
    )
    weekly_shortage = np.asarray(
        [record["stockout_units"] for record in records], dtype=np.float64
    )
    return {
        "weeks": len(records),
        "fill_rate_total": float(sold.sum() / demand.sum()) if demand.sum() else 1.0,
        "fill_rate_pp": fill_rate_pp.tolist(),
        "mean_end_inventory_days": float(inventory_days.mean()),
        "mean_end_inventory_days_pp": inventory_days.mean(axis=0).tolist(),
        "footprint_clip_rate_pct": float(
            np.mean([bool(record["order_clipped_by_footprint"]) for record in records])
            * 100.0
        ),
        "stockout_units_total": float(shortage.sum()),
        "stockout_units_weekly_mean": float(weekly_shortage.mean()),
        "stockout_units_weekly_p95": float(np.percentile(weekly_shortage, 95)),
        "stockout_units_weekly_max": float(weekly_shortage.max()),
        "weeks_above_stockout_target": int(
            np.sum(weekly_shortage > config.WEEKLY_STOCKOUT_TARGET_UNITS)
        ),
        "profit_total": float(
            sum(record["revenue"] - record["total_cost"] for record in records)
        ),
    }


def select_balanced_candidate(candidates: list[dict]) -> dict:
    """Choose least inventory among candidates satisfying service targets."""
    if not candidates:
        raise ValueError("candidates must not be empty")
    eligible = [
        candidate
        for candidate in candidates
        if candidate["fill_rate_total"] >= config.TARGET_FILL_RATE
        and min(candidate["fill_rate_pp"]) >= config.WARNING_FILL_RATE
        and candidate["mean_end_inventory_days"]
        <= config.TARGET_MAX_END_INVENTORY_DAYS
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda item: (
                item["mean_end_inventory_days"],
                -item["profit_total"],
                item["coverage_factor"],
            ),
        )
        return {**selected, "status": "target_met"}
    selected = max(
        candidates,
        key=lambda item: (
            min(item["fill_rate_pp"]),
            item["fill_rate_total"],
            -item["mean_end_inventory_days"],
            item["profit_total"],
        ),
    )
    return {**selected, "status": "target_not_met"}


def _run_one(coverage_factor: float, seed: int) -> dict:
    env = WeeklyRetailEnv(
        demand_generator=HolidayDemandGenerator(seed=seed),
        margin_bonus_weight=0.0,
    )
    state = env.reset()
    records = []
    done = False
    while not done and len(records) < NUM_WEEKS:
        state, _, done, info = env.step(order_up_to_action(state, coverage_factor))
        records.append(info)
    return summarize_frontier_records(records)


def _aggregate_factor(coverage_factor: float) -> dict:
    runs = [_run_one(coverage_factor, seed) for seed in DIAGNOSTIC_SEEDS]
    return {
        "coverage_factor": coverage_factor,
        "fill_rate_total": float(np.mean([run["fill_rate_total"] for run in runs])),
        "fill_rate_pp": np.mean([run["fill_rate_pp"] for run in runs], axis=0).tolist(),
        "mean_end_inventory_days": float(
            np.mean([run["mean_end_inventory_days"] for run in runs])
        ),
        "mean_end_inventory_days_pp": np.mean(
            [run["mean_end_inventory_days_pp"] for run in runs], axis=0
        ).tolist(),
        "footprint_clip_rate_pct": float(
            np.mean([run["footprint_clip_rate_pct"] for run in runs])
        ),
        "stockout_units_total": float(
            np.mean([run["stockout_units_total"] for run in runs])
        ),
        "stockout_units_weekly_mean": float(
            np.mean([run["stockout_units_weekly_mean"] for run in runs])
        ),
        "stockout_units_weekly_p95": float(
            np.mean([run["stockout_units_weekly_p95"] for run in runs])
        ),
        "stockout_units_weekly_max": float(
            np.mean([run["stockout_units_weekly_max"] for run in runs])
        ),
        "weeks_above_stockout_target": float(
            np.mean([run["weeks_above_stockout_target"] for run in runs])
        ),
        "profit_total": float(np.mean([run["profit_total"] for run in runs])),
        "seed_runs": runs,
    }


def run_diagnostic(output_path: Path = DEFAULT_OUTPUT) -> dict:
    if FIXED_RETAIL_STORE_AREA_M2 != 25.0:
        raise RuntimeError("This diagnostic requires the store area to remain fixed at 25 m²")
    candidates = [_aggregate_factor(factor) for factor in COVERAGE_FACTORS]
    artifact = {
        "schema_version": 2,
        "purpose": "service_inventory_frontier_under_fixed_area",
        "fixed_retail_store_area_m2": FIXED_RETAIL_STORE_AREA_M2,
        "targets": {
            "fill_rate_total": config.TARGET_FILL_RATE,
            "minimum_fill_rate_per_product": config.WARNING_FILL_RATE,
            "maximum_mean_end_inventory_days": config.TARGET_MAX_END_INVENTORY_DAYS,
            "weekly_stockout_units": config.WEEKLY_STOCKOUT_TARGET_UNITS,
        },
        "replenishment_days": list(config.RETAIL_REPLENISHMENT_DAYS),
        "seeds": list(DIAGNOSTIC_SEEDS),
        "candidates": candidates,
        "selected": select_balanced_candidate(candidates),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=output_path.parent, prefix=".frontier-", suffix=".json")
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
    result = run_diagnostic()
    selected = result["selected"]
    print(
        f"{selected['status']}: coverage={selected['coverage_factor']}, "
        f"fill={selected['fill_rate_total']:.3f}, "
        f"inventory_days={selected['mean_end_inventory_days']:.2f}"
    )
