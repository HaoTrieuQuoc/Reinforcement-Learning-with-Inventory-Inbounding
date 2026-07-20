"""Kiểm tra reward margin-per-m² và breakdown per-product trong WeeklyRetailEnv."""

import numpy as np
import pytest

import config
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import (
    MARGIN_PER_M2,
    RETAIL_FOOTPRINT_M2,
    RETAIL_STORE_AREA_M2,
    WeeklyRetailEnv,
)


def test_margin_per_m2_matches_worked_example():
    # iPhone/Watch (space-efficient, high margin) should clearly exceed
    # iPad (space-inefficient, lower margin) — the whole basis of the
    # product-mix allocation goal.
    idx = {name: i for i, name in enumerate(config.PRODUCTS)}
    assert MARGIN_PER_M2[idx["iphone"]] == pytest.approx(100_000_000, rel=1e-3)
    assert MARGIN_PER_M2[idx["ipad"]] == pytest.approx(36_000_000, rel=1e-3)
    assert MARGIN_PER_M2[idx["apple_watch"]] == pytest.approx(50_000_000, rel=1e-3)
    assert MARGIN_PER_M2[idx["iphone"]] > MARGIN_PER_M2[idx["ipad"]]
    assert MARGIN_PER_M2[idx["apple_watch"]] > MARGIN_PER_M2[idx["ipad"]]


def test_margin_per_m2_length_matches_num_products():
    assert len(MARGIN_PER_M2) == config.NUM_PRODUCTS
    assert len(RETAIL_FOOTPRINT_M2) == config.NUM_PRODUCTS
    assert np.all(MARGIN_PER_M2 > 0)


def test_margin_bonus_zero_when_nothing_sells():
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=0))
    env.reset()
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    # Demand always samples > 0 for at least one product, but with zero
    # inventory and zero new order, nothing can be sold this week.
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS))
    assert info["margin_bonus"] == pytest.approx(0.0, abs=1e-6)


def test_margin_bonus_positive_when_products_sell():
    env = WeeklyRetailEnv(
        HolidayDemandGenerator(seed=0), margin_bonus_weight=0.0296
    )
    env.reset()
    _, _, _, info = env.step(np.array([10, 10, 5, 10, 20], dtype=np.float32))
    assert info["margin_bonus"] > 0


def test_margin_bonus_is_disabled_by_default_for_service_policy():
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=0))
    _, _, _, info = env.step(np.array([10, 10, 5, 10, 20], dtype=np.float32))
    assert info["margin_bonus"] == pytest.approx(0.0)


def test_per_product_reward_shape_and_sums_to_scalar_reward():
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=1))
    env.reset()
    _, reward, _, info = env.step(np.array([10, 10, 5, 10, 20], dtype=np.float32))

    per_product = info["per_product_reward"]
    assert len(per_product) == config.NUM_PRODUCTS
    assert np.sum(per_product) == pytest.approx(reward, rel=1e-4)


def test_per_product_reward_index_aligned_with_products():
    """A product that sells nothing while others do should contribute
    less to its own per-product reward slot than a product that sells."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=2))
    env.reset()
    # Order only iPhone (index 0); leave every other product at zero stock
    # and zero order, so only index 0 can plausibly earn revenue+bonus.
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    order = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    order[0] = 30
    _, _, _, info = env.step(order)

    per_product = info["per_product_reward"]
    # Products 1-4 received no stock and no order: they can only carry
    # storage/shortage cost (<=0), never positive margin bonus or revenue.
    assert per_product[0] >= per_product[1]
    assert per_product[0] >= per_product[2]
    assert per_product[0] >= per_product[3]
    assert per_product[0] >= per_product[4]


def test_existing_footprint_and_shortage_behavior_unchanged():
    """Regression: the margin-bonus addition must not alter the pre-existing
    footprint-clip / shortage-penalty mechanics themselves."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=3))
    env.reset()
    huge_order = config.MAX_ORDER.copy()
    _, _, _, info = env.step(huge_order)

    assert info["retail_m2_after_order"] <= RETAIL_STORE_AREA_M2 + 1e-6
    assert "order_clipped_by_footprint" in info
    assert "shortage" in info


def test_per_product_reward_sums_to_scalar_reward_with_zero_order():
    """Edge case: zero order, zero starting inventory — nothing to sell,
    only shortage cost/stockout should flow into the per-product breakdown,
    but the sum contract must still hold exactly."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=4))
    env.reset()
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, reward, _, info = env.step(np.zeros(config.NUM_PRODUCTS))

    per_product = info["per_product_reward"]
    assert len(per_product) == config.NUM_PRODUCTS
    assert np.sum(per_product) == pytest.approx(reward, rel=1e-4)


def test_per_product_reward_sums_to_scalar_reward_when_footprint_clipped():
    """Edge case: an order large enough to be clipped by store m² capacity
    (config.MAX_ORDER already exceeds RETAIL_STORE_AREA_M2 in footprint
    terms) — the breakdown must still sum to the scalar reward."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=5))
    env.reset()
    huge_order = config.MAX_ORDER.copy()
    _, reward, _, info = env.step(huge_order)

    assert info["order_clipped_by_footprint"] is True
    per_product = info["per_product_reward"]
    assert np.sum(per_product) == pytest.approx(reward, rel=1e-4)


def test_per_product_reward_sums_to_scalar_reward_when_order_exceeds_max_order():
    """Edge case: requesting more than config.MAX_ORDER per product triggers
    the order_clipped_by_max_order path — sum contract must still hold."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=6))
    env.reset()
    over_max_order = config.MAX_ORDER.copy() * 5
    _, reward, _, info = env.step(over_max_order)

    assert info["order_clipped_by_max_order"] is True
    per_product = info["per_product_reward"]
    assert np.sum(per_product) == pytest.approx(reward, rel=1e-4)


def test_stockout_units_pp_shape_and_sum_matches_scalar_stockout():
    """stockout_units_pp must be a length-NUM_PRODUCTS array whose sum
    equals the scalar stockout_units total for the same week."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=7))
    env.reset()
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS))

    stockout_pp = info["stockout_units_pp"]
    assert len(stockout_pp) == config.NUM_PRODUCTS
    assert np.all(stockout_pp >= 0)
    assert np.sum(stockout_pp) == pytest.approx(info["stockout_units"], rel=1e-4)


def test_stockout_units_pp_zero_when_no_shortage():
    """With inventory maxed out for every product, nothing should be out
    of stock, so every per-product stockout entry stays at zero."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=8))
    env.reset()
    env.inventory = config.MAX_CAPACITY.copy().astype(np.float32)
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS))

    stockout_pp = info["stockout_units_pp"]
    assert np.sum(stockout_pp) == pytest.approx(0.0, abs=1e-6)
    assert info["stockout_units"] == 0


def test_stockout_units_pp_positive_when_demand_unmet():
    """With zero inventory and zero order, whichever products have demand
    this week must show up with a positive per-product stockout count."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=9))
    env.reset()
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS))

    stockout_pp = info["stockout_units_pp"]
    assert info["stockout_units"] > 0
    assert np.sum(stockout_pp) == pytest.approx(info["stockout_units"], rel=1e-4)
    # At least one product must carry the shortage that produced the
    # nonzero scalar total.
    assert np.any(stockout_pp > 0)
