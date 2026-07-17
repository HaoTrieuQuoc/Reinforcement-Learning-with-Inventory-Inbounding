"""Tests for dashboard/backend/rollout.py's weekly/m² retail model.

Covers the contract rollout.py implements: WeeklyRetailEnv-backed rollouts
for all 4 comparison algorithms (random, q_learning, sarsa, sac), each
capped at 52 weeks, plus the m²-based floor allocation helper that replaced
the old carton-based one.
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
requires_checkpoint = pytest.mark.skipif(
    not os.path.exists(ACTOR_PATH), reason="outputs/actor.pth checkpoint not found"
)

EXPECTED_RECORD_KEYS = {
    "week",
    "order_qty",
    "inventory_after",
    "inventory_footprint",
    "retail_m2_after_order",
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
}

# random/q_learning/sarsa need no checkpoint; keep the suite fast by using
# them for the algo-parametrized structural checks, and reserve `sac` for
# tests that specifically care about the checkpoint-loading path.
FAST_ALGOS = ["random", "q_learning", "sarsa"]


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
