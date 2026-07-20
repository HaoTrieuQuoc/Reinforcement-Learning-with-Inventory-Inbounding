import numpy as np
import pytest

import config
from experiments import diagnose_service_inventory_frontier as frontier


def test_order_up_to_policy_targets_forecast_coverage_and_respects_max_order():
    state = np.zeros(26, dtype=np.float32)
    state[:5] = np.array([10, 10, 10, 10, 10]) / config.MAX_CAPACITY
    state[5:10] = np.array([40, 30, 20, 30, 90]) / 100.0
    action = frontier.order_up_to_action(state, coverage_factor=1.2)
    expected = np.clip(
        (np.array([40, 30, 20, 30, 90]) * 1.2 - 10)
        / len(config.RETAIL_REPLENISHMENT_DAYS),
        0,
        config.MAX_ORDER,
    )
    np.testing.assert_allclose(action, expected)


def test_frontier_summary_reconciles_service_and_inventory_metrics():
    record = {
        "demand_units_pp": [10, 20, 10, 20, 40],
        "sold_units_pp": [9, 19, 10, 18, 38],
        "stockout_units_pp": [1, 1, 0, 2, 2],
        "stockout_units": 6,
        "inventory_days_pp": [1, 2, 0.5, 1.5, 2.5],
        "order_clipped_by_footprint": True,
        "revenue": 1_000,
        "total_cost": 400,
    }
    summary = frontier.summarize_frontier_records([record] * 52)
    assert summary["weeks"] == 52
    assert summary["fill_rate_total"] == pytest.approx(94 / 100)
    np.testing.assert_allclose(summary["fill_rate_pp"], [0.9, 0.95, 1.0, 0.9, 0.95])
    np.testing.assert_allclose(summary["mean_end_inventory_days_pp"], [1, 2, 0.5, 1.5, 2.5])
    assert summary["footprint_clip_rate_pct"] == pytest.approx(100)
    assert summary["stockout_units_weekly_mean"] == pytest.approx(6)
    assert summary["stockout_units_weekly_p95"] == pytest.approx(6)
    assert summary["weeks_above_stockout_target"] == 0


def test_balanced_selector_prefers_low_inventory_among_service_eligible_candidates():
    candidates = [
        {"coverage_factor": 1.0, "fill_rate_total": 0.96, "fill_rate_pp": [0.95] * 5, "mean_end_inventory_days": 1.0, "profit_total": 100},
        {"coverage_factor": 1.2, "fill_rate_total": 0.98, "fill_rate_pp": [0.97] * 5, "mean_end_inventory_days": 1.8, "profit_total": 100},
        {"coverage_factor": 1.4, "fill_rate_total": 0.99, "fill_rate_pp": [0.98] * 5, "mean_end_inventory_days": 2.7, "profit_total": 120},
    ]
    selected = frontier.select_balanced_candidate(candidates)
    assert selected["status"] == "target_met"
    assert selected["coverage_factor"] == pytest.approx(1.2)


def test_frontier_keeps_store_area_fixed_at_25_square_metres():
    assert frontier.FIXED_RETAIL_STORE_AREA_M2 == pytest.approx(25.0)
