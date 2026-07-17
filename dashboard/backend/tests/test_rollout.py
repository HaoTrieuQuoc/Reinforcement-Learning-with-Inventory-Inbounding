"""Red-phase tests for dashboard/backend/rollout.py (Phase 1: Backend
Scaffolding, TDD).

rollout.py currently only contains stubs that `raise NotImplementedError`.
These tests encode the contract documented in rollout.py's docstrings and
in plans/warehouse-3d-dashboard/phase-01-backend-scaffolding.md's Success
Criteria / Risks, and are expected to FAIL (red) until Phase 1 fills in the
implementation. Do not implement rollout.py from this test file.
"""

import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
sys.path.insert(0, REPO_ROOT)

import config  # noqa: E402
from dashboard.backend import rollout  # noqa: E402

ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor.pth")

pytestmark = pytest.mark.skipif(
    not os.path.exists(ACTOR_PATH),
    reason="outputs/actor.pth checkpoint not found",
)


# ---------------------------------------------------------------------------
# compute_allocated_cartons()
# ---------------------------------------------------------------------------


def test_compute_allocated_cartons_returns_one_value_per_product():
    allocated = rollout.compute_allocated_cartons()
    assert len(allocated) == config.NUM_PRODUCTS


def test_compute_allocated_cartons_sums_to_total_warehouse_cartons():
    allocated = rollout.compute_allocated_cartons()
    assert np.sum(allocated) == pytest.approx(config.TOTAL_WAREHOUSE_CARTONS, abs=1e-3)


def test_compute_allocated_cartons_matches_independent_formula():
    # Cross-check against the same carton-weighted target-buffer formula
    # used in rollout.py, computed independently here so this test doesn't
    # just restate the implementation.
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER
        * config.AVG_DAILY_DEMAND
        * config.REPLENISHMENT_CYCLE_DAYS
    )
    buffer_cartons = target_buffer / config.UNITS_PER_CARTON
    expected = (
        config.TOTAL_WAREHOUSE_CARTONS * buffer_cartons / np.sum(buffer_cartons)
    )

    actual = rollout.compute_allocated_cartons()

    np.testing.assert_allclose(actual, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# compute_overstock_per_product()
# ---------------------------------------------------------------------------


def _expected_overstock(warehouse_inventory):
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER
        * config.AVG_DAILY_DEMAND
        * config.REPLENISHMENT_CYCLE_DAYS
    )
    return np.maximum(np.asarray(warehouse_inventory) - target_buffer, 0)


def test_compute_overstock_per_product_all_zero_inventory_is_zero_overstock():
    warehouse_inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    result = rollout.compute_overstock_per_product(warehouse_inventory)

    np.testing.assert_allclose(
        result, _expected_overstock(warehouse_inventory), atol=1e-6
    )
    assert np.all(np.asarray(result) == 0)


def test_compute_overstock_per_product_single_product_above_buffer():
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER
        * config.AVG_DAILY_DEMAND
        * config.REPLENISHMENT_CYCLE_DAYS
    )
    warehouse_inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    # Push product 0 deliberately above its own target buffer only.
    warehouse_inventory[0] = target_buffer[0] + 25.0

    result = np.asarray(rollout.compute_overstock_per_product(warehouse_inventory))
    expected = _expected_overstock(warehouse_inventory)

    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert result[0] > 0
    for i in range(1, config.NUM_PRODUCTS):
        assert result[i] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# load_actor()
# ---------------------------------------------------------------------------


def test_load_actor_raises_file_not_found_for_missing_checkpoint(monkeypatch):
    """Per the docstring: 'Raises FileNotFoundError if missing.'

    Phase 1's implementation should expose the checkpoint path as a
    monkeypatchable module attribute (e.g. rollout.ACTOR_PATH) so tests can
    exercise the missing-file path without touching the real checkpoint.
    """
    monkeypatch.setattr(
        rollout, "ACTOR_PATH", "/nonexistent/path/to/actor.pth", raising=False
    )
    with pytest.raises(FileNotFoundError):
        rollout.load_actor()


def test_load_actor_succeeds_for_real_checkpoint():
    actor = rollout.load_actor()
    assert actor is not None


# ---------------------------------------------------------------------------
# run_rollout()
# ---------------------------------------------------------------------------


def test_run_rollout_returns_episode_length_records_in_day_order():
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)

    assert len(records) == config.EPISODE_LENGTH
    days = [r["day"] for r in records]
    assert days == list(range(1, config.EPISODE_LENGTH + 1))


def test_run_rollout_per_product_overstock_sums_to_total_field():
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)

    for r in records:
        assert sum(r["overstock_units_per_product"]) == pytest.approx(
            r["overstock_units_total"], abs=1e-3
        )


def test_run_rollout_overstock_total_matches_env_reported_total():
    """HIGH-risk mitigation test: checked against every day of a full
    rollout, not just a spot check, per phase-01's Risks section."""
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)

    mismatches = [
        r["day"]
        for r in records
        if abs(r["overstock_units_total"] - r["overstock_units_total_env"]) > 1e-3
    ]
    assert mismatches == [], (
        f"overstock_units_total diverged from overstock_units_total_env on "
        f"days: {mismatches}"
    )


def test_run_rollout_per_product_cartons_sums_to_total_cartons_field():
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)

    for r in records:
        assert sum(r["wh_cartons_occupied_per_product"]) == pytest.approx(
            r["wh_cartons_occupied"], abs=1e-3
        )


def test_run_rollout_records_have_expected_keys():
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)
    expected_keys = {
        "day",
        "warehouse_inventory",
        "wh_cartons_occupied",
        "wh_cartons_occupied_per_product",
        "overstock_units_per_product",
        "overstock_units_total",
        "overstock_units_total_env",
        "fill_efficiency_score_per_product",
        "daily_cost",
        "cumulative_cost",
        "stockout",
    }
    for r in records:
        assert expected_keys.issubset(r.keys())


def test_run_rollout_cumulative_cost_is_running_sum_of_daily_cost():
    records = rollout.run_rollout(seed=rollout.DEFAULT_SEED)

    running_total = 0.0
    for r in records:
        running_total += r["daily_cost"]
        assert r["cumulative_cost"] == pytest.approx(running_total, abs=1e-3)


def test_run_rollout_is_deterministic_across_separate_invocations():
    """HIGH-risk mitigation test: two separately-invoked rollout calls
    (simulating two process starts) must produce identical records, per
    phase-01's Risks section — otherwise an unseeded demand generator would
    make the rollout look 'deterministic' per-run but actually differ across
    backend restarts."""
    records_a = rollout.run_rollout(seed=42)
    records_b = rollout.run_rollout(seed=42)

    assert len(records_a) == len(records_b)
    for ra, rb in zip(records_a, records_b):
        assert ra["day"] == rb["day"]
        np.testing.assert_allclose(
            ra["warehouse_inventory"], rb["warehouse_inventory"], atol=1e-9
        )
        np.testing.assert_allclose(
            ra["overstock_units_per_product"],
            rb["overstock_units_per_product"],
            atol=1e-9,
        )
        assert ra["daily_cost"] == pytest.approx(rb["daily_cost"], abs=1e-9)
        assert ra["cumulative_cost"] == pytest.approx(rb["cumulative_cost"], abs=1e-9)
        assert ra["stockout"] == rb["stockout"]
