"""Tests for dashboard/backend/rollout.py's weekly/m² retail model.

Covers the contract rollout.py implements: WeeklyRetailEnv-backed rollouts
for all 4 comparison algorithms (random, q_learning, sarsa, sac), each
capped at 52 weeks, plus the m²-based floor allocation helper that replaced
the old carton-based one.
"""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
sys.path.insert(0, REPO_ROOT)

import config  # noqa: E402
from dashboard.backend import rollout  # noqa: E402

requires_checkpoint = pytest.mark.skipif(
    not os.path.exists(rollout.ACTOR_PATH),
    reason=f"{rollout.ACTOR_PATH} checkpoint not found",
)

EXPECTED_RECORD_KEYS = {
    "week",
    "order_qty",
    "order_qty_initial",
    "order_qty_midweek",
    "replenishments_per_week",
    "replenishment_days",
    "inventory_after_order",
    "inventory_after_midweek_order",
    "inventory_after",
    "inventory_footprint",
    "inventory_footprint_after_order",
    "inventory_footprint_after_midweek_order",
    "retail_m2_after_order",
    "retail_m2_after_midweek_order",
    "retail_m2_peak_after_replenishment",
    "retail_m2_capacity",
    "retail_m2_pct",
    "procurement",
    "storage",
    "shortage",
    "revenue",
    "sold_units",
    "total_cost",
    "cumulative_cost",
    "stockout_units",
    "weekly_stockout_target_units",
    "service_excess_penalty",
    "service_excess_penalty_pp",
    "service_fill_gap_penalty",
    "service_fill_gap_penalty_pp",
    "service_reward_penalty",
    "service_reward_penalty_pp",
    "inventory_excess_penalty",
    "inventory_excess_penalty_pp",
    "inventory_excess_units_pp",
    "reward_shaping_penalty",
    "reward_shaping_penalty_pp",
    "stockout_units_pp",
    "shortage_cost_pp",
    "demand_units_pp",
    "sold_units_pp",
    "fill_rate_pp",
    "fill_rate_total",
    "inventory_days_pp",
    "stockout_days_pp",
    "service_target_fill_rate",
    "target_max_inventory_days",
    "profit",
}

# random/q_learning/sarsa need no checkpoint; keep the suite fast by using
# them for the algo-parametrized structural checks, and reserve `sac` for
# tests that specifically care about the checkpoint-loading path.
FAST_ALGOS = ["random", "q_learning", "sarsa"]


def test_runtime_release_requires_matching_manifest_hash_and_economics(tmp_path):
    env = rollout._make_env(42)
    agent = rollout.SACAlphaLR(len(env.reset()), config.NUM_PRODUCTS, config.MAX_ORDER, "cpu")
    actor = tmp_path / "actor.pth"
    torch.save(agent.actor.state_dict(), actor)
    manifest = tmp_path / "release.json"
    payload = {
        "schema_version": 1,
        "status": "released",
        "run_id": "test-run",
        "checkpoint": {
            "path": str(actor),
            "sha256": hashlib.sha256(actor.read_bytes()).hexdigest(),
            "state_dim": 26,
            "action_dim": 5,
        },
        "effective_economics": {
            "shortage_penalty_rate": 0.10,
            "annual_carrying_rate": 0.20,
            "margin_bonus_weight": 0.0,
        },
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    path, economics, info = rollout.resolve_runtime_release(
        manifest, "fallback.pth", expected_actor=actor
    )
    assert path == str(actor)
    assert economics == payload["effective_economics"]
    assert info["status"] == "released"

    payload["checkpoint"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    path, economics, info = rollout.resolve_runtime_release(
        manifest, "fallback.pth", expected_actor=actor
    )
    assert path == "fallback.pth"
    assert economics is None
    assert info["status"] == "fallback"


def test_runtime_release_falls_back_for_corrupt_matching_hash_checkpoint(tmp_path):
    actor = tmp_path / "actor.pth"
    actor.write_bytes(b"not a torch checkpoint")
    manifest = tmp_path / "release.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "status": "released",
        "checkpoint": {
            "path": str(actor),
            "sha256": hashlib.sha256(actor.read_bytes()).hexdigest(),
            "state_dim": 26,
            "action_dim": 5,
        },
        "effective_economics": {
            "shortage_penalty_rate": 0.10,
            "annual_carrying_rate": 0.20,
            "margin_bonus_weight": 0.0,
        },
    }), encoding="utf-8")
    path, economics, info = rollout.resolve_runtime_release(
        manifest, "fallback.pth", expected_actor=actor
    )
    assert path == "fallback.pth"
    assert economics is None
    assert info == {"status": "fallback", "reason": "invalid_release"}


def test_algorithms_metadata_has_all_four_entries():
    assert rollout.ALGORITHM_KEYS == ["random", "q_learning", "sarsa", "sac"]
    for entry in rollout.ALGORITHMS:
        assert "key" in entry and "label" in entry


def test_compute_allocated_m2_returns_one_value_per_product():
    allocated = rollout.compute_allocated_m2()
    assert len(allocated) == config.NUM_PRODUCTS


def test_compute_allocated_m2_sums_to_store_area():
    allocated = rollout.compute_allocated_m2()
    assert np.sum(allocated) == pytest.approx(rollout.RETAIL_STORE_AREA_M2, abs=1e-3)


def test_period_metadata_declares_full_week_comparison():
    assert rollout.build_periods_metadata() == {
        "schema_version": 2,
        "step_unit": "week",
        "step_days": 7,
        "replenishments_per_week": 2,
        "replenishment_days": [0, 3],
        "comparison_weeks": 52,
        "simulation_days": 364,
        "record_financial_period": "per_week",
    }


def test_service_metadata_declares_fixed_area_and_balance_targets():
    assert rollout.build_service_metadata() == {
        "schema_version": 1,
        "retail_store_area_m2": 25.0,
        "target_fill_rate": config.TARGET_FILL_RATE,
        "warning_fill_rate": config.WARNING_FILL_RATE,
        "target_max_end_inventory_days": config.TARGET_MAX_END_INVENTORY_DAYS,
        "weekly_stockout_target_units": config.WEEKLY_STOCKOUT_TARGET_UNITS,
        "service_excess_penalty_rate": config.SERVICE_EXCESS_PENALTY_RATE,
        "service_fill_gap_penalty_rate": config.SERVICE_FILL_GAP_PENALTY_RATE,
        "inventory_excess_penalty_rate": config.INVENTORY_EXCESS_PENALTY_RATE,
    }


def test_economics_metadata_has_provenance_units_and_effective_values():
    env = rollout._make_env(
        42,
        economics={
            "shortage_penalty_rate": 0.05,
            "annual_carrying_rate": 0.12,
            "margin_bonus_weight": 0.0148,
        },
    )
    metadata = rollout.build_economics_metadata(env)

    assert metadata["schema_version"] == 1
    assert metadata["products"] == rollout.PRODUCT_LABELS
    assert metadata["effective_rates"] == pytest.approx({
        "shortage_penalty_rate": 0.05,
        "annual_carrying_rate": 0.12,
        "margin_bonus_weight": 0.0148,
    })
    for field in (
        "purchase_cost_vnd_per_unit",
        "procurement_weight",
        "effective_procurement_cost_vnd_per_unit",
        "retail_price_vnd_per_unit",
        "gross_profit_vnd_per_unit",
        "gross_markup_on_cost",
        "gross_margin_on_revenue",
        "storage_cost_vnd_per_unit_day",
        "shortage_cost_vnd_per_unmet_unit",
    ):
        assert len(metadata[field]) == config.NUM_PRODUCTS
    expected_effective_cost = config.PURCHASE_COST * config.PROCUREMENT_WEIGHT
    expected_gross_profit = metadata["retail_price_vnd_per_unit"] - expected_effective_cost
    np.testing.assert_allclose(
        metadata["effective_procurement_cost_vnd_per_unit"], expected_effective_cost
    )
    np.testing.assert_allclose(
        metadata["gross_profit_vnd_per_unit"], expected_gross_profit
    )
    np.testing.assert_allclose(
        metadata["gross_markup_on_cost"],
        expected_gross_profit / expected_effective_cost,
    )
    np.testing.assert_allclose(
        metadata["gross_margin_on_revenue"],
        expected_gross_profit / metadata["retail_price_vnd_per_unit"],
    )
    assert metadata["units"]["record_costs"] == "VND/week"
    assert metadata["units"]["gross_profit"] == "VND/sold unit before storage and shortage"
    assert metadata["sources"]
    for source in metadata["sources"]:
        assert source["url"].startswith("https://")
        assert source["observation_period"]
        assert source["status"] in {
            "assumption",
            "derived_estimate",
            "market_benchmark",
            "private_not_available",
        }


def test_economics_cache_key_changes_with_effective_runtime_config(monkeypatch):
    monkeypatch.setattr(rollout, "RUNTIME_ECONOMICS", {"shortage_penalty_rate": 0.05})
    low = rollout.economics_cache_key()
    monkeypatch.setattr(rollout, "RUNTIME_ECONOMICS", {"shortage_penalty_rate": 0.20})
    high = rollout.economics_cache_key()
    assert low != high


def test_run_rollout_rejects_unknown_algo():
    with pytest.raises(ValueError):
        rollout.run_rollout("not_a_real_algo")


def test_run_rollout_rejects_invalid_manual_scenario():
    with pytest.raises(ValueError):
        rollout.run_rollout("sac", demand=[1, 2, 3])
    with pytest.raises(ValueError):
        rollout.run_rollout("sac", holiday_scale=8.0)


def test_build_holidays_scales_peaks_without_mutating_config():
    original = np.asarray(
        config.BUSINESS_CONFIG["holidays"][20]["peak_per_product"],
        dtype=np.float32,
    ).copy()
    scaled = rollout.build_holidays(2.0)[20]["peak_per_product"]
    np.testing.assert_allclose(scaled, 1.0 + (original - 1.0) * 2.0)
    np.testing.assert_allclose(
        config.BUSINESS_CONFIG["holidays"][20]["peak_per_product"], original
    )


@pytest.mark.parametrize("algo", FAST_ALGOS)
def test_run_rollout_returns_up_to_52_weeks_in_order(algo):
    records = rollout.run_rollout(algo, seed=rollout.DEFAULT_SEED)

    assert 0 < len(records) <= rollout.NUM_WEEKS
    weeks = [r["week"] for r in records]
    assert weeks == list(range(1, len(records) + 1))


@pytest.mark.parametrize("algo", FAST_ALGOS)
def test_run_rollout_records_have_expected_keys(algo):
    records = rollout.run_rollout(algo, seed=rollout.DEFAULT_SEED)
    for r in records:
        assert EXPECTED_RECORD_KEYS.issubset(r.keys())


def test_run_rollout_per_product_fields_reconcile_with_scalars():
    records = rollout.run_rollout("random", seed=rollout.DEFAULT_SEED)
    assert len(records) == rollout.NUM_WEEKS
    for record in records:
        after_order = np.asarray(record["inventory_after_order"])
        after_order_m2 = np.asarray(record["inventory_footprint_after_order"])
        after_midweek = np.asarray(record["inventory_after_midweek_order"])
        after_midweek_m2 = np.asarray(
            record["inventory_footprint_after_midweek_order"]
        )
        stockout_pp = np.asarray(record["stockout_units_pp"])
        shortage_cost_pp = np.asarray(record["shortage_cost_pp"])
        demand_pp = np.asarray(record["demand_units_pp"])
        sold_pp = np.asarray(record["sold_units_pp"])
        fill_rate_pp = np.asarray(record["fill_rate_pp"])
        assert after_order.shape == (config.NUM_PRODUCTS,)
        np.testing.assert_allclose(
            after_order_m2,
            after_order * rollout.RETAIL_FOOTPRINT_M2,
        )
        assert after_order_m2.sum() == pytest.approx(record["retail_m2_after_order"])
        np.testing.assert_allclose(
            after_midweek_m2,
            after_midweek * rollout.RETAIL_FOOTPRINT_M2,
        )
        assert after_midweek_m2.sum() == pytest.approx(
            record["retail_m2_after_midweek_order"]
        )
        assert (
            record["retail_m2_peak_after_replenishment"]
            <= record["retail_m2_capacity"] + 1e-5
        )
        np.testing.assert_allclose(
            np.asarray(record["order_qty"]),
            np.asarray(record["order_qty_initial"])
            + np.asarray(record["order_qty_midweek"]),
        )
        assert stockout_pp.sum() == pytest.approx(record["stockout_units"])
        assert shortage_cost_pp.sum() == pytest.approx(record["shortage"])
        np.testing.assert_allclose(demand_pp, sold_pp + stockout_pp)
        np.testing.assert_allclose(
            fill_rate_pp,
            np.divide(
                sold_pp,
                demand_pp,
                out=np.ones_like(sold_pp),
                where=demand_pp > 0,
            ),
        )
        assert record["fill_rate_total"] == pytest.approx(
            sold_pp.sum() / demand_pp.sum()
        )
        assert record["profit"] == pytest.approx(
            record["revenue"] - record["total_cost"]
        )


@pytest.mark.parametrize("algo", FAST_ALGOS)
def test_run_rollout_cumulative_cost_is_running_sum_of_total_cost(algo):
    records = rollout.run_rollout(algo, seed=rollout.DEFAULT_SEED)

    running_total = 0.0
    for r in records:
        running_total += r["total_cost"]
        assert r["cumulative_cost"] == pytest.approx(running_total, abs=1e-3)


def test_run_rollout_random_is_deterministic_across_separate_invocations():
    """Two separately-invoked rollout calls (simulating two process starts)
    must produce identical records for the same seed — otherwise an
    unseeded demand generator would make a single run look deterministic
    while actually differing across backend restarts."""
    records_a = rollout.run_rollout("random", seed=42)
    records_b = rollout.run_rollout("random", seed=42)

    assert len(records_a) == len(records_b)
    for ra, rb in zip(records_a, records_b):
        assert ra["week"] == rb["week"]
        np.testing.assert_allclose(ra["inventory_after"], rb["inventory_after"], atol=1e-9)
        assert ra["total_cost"] == pytest.approx(rb["total_cost"], abs=1e-9)
        assert ra["cumulative_cost"] == pytest.approx(rb["cumulative_cost"], abs=1e-9)
        assert ra["stockout_units"] == rb["stockout_units"]


def test_load_sac_actor_raises_file_not_found_for_missing_checkpoint(monkeypatch):
    monkeypatch.setattr(rollout, "ACTOR_PATH", "/nonexistent/path/to/actor.pth")
    with pytest.raises(FileNotFoundError):
        rollout._load_sac_actor()


@requires_checkpoint
def test_run_rollout_sac_returns_up_to_52_weeks_with_expected_keys():
    records = rollout.run_rollout("sac", seed=rollout.DEFAULT_SEED)

    assert 0 < len(records) <= rollout.NUM_WEEKS
    for r in records:
        assert EXPECTED_RECORD_KEYS.issubset(r.keys())
