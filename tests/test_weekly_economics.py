"""Contract tests for the calibrated weekly-retail economics."""

import numpy as np
import pytest

import config
from env.advanced_demand_generator import HolidayDemandGenerator
from env import multi_echelon_env, single_product_env
from env.weekly_retail_env import (
    RETAIL_FOOTPRINT_M2,
    RETAIL_STORE_AREA_M2,
    WeeklyRetailEnv,
)


def make_env(**kwargs):
    return WeeklyRetailEnv(HolidayDemandGenerator(seed=17), **kwargs)


class ConstantDemandGenerator:
    """Deterministic demand for replenishment/reward contract tests."""

    def __init__(self, daily_demand):
        self.mean = np.asarray(daily_demand, dtype=np.float32)

    def generate(self, day):
        return self.mean.astype(np.int32).copy()


def test_canonical_shortage_and_storage_rates():
    assert config.SHORTAGE_PENALTY_RATE == pytest.approx(0.10)
    assert config.INVENTORY_CARRYING_RATE_ANNUAL == pytest.approx(0.20)
    np.testing.assert_allclose(
        config.SHORTAGE_PENALTY,
        config.PURCHASE_COST * config.SHORTAGE_PENALTY_RATE,
    )


def test_retail_store_area_is_a_fixed_25_square_metres():
    assert RETAIL_STORE_AREA_M2 == pytest.approx(25.0)
    np.testing.assert_allclose(
        config.RETAIL_STORAGE_COST_DAY,
        config.PURCHASE_COST * config.INVENTORY_CARRYING_RATE_ANNUAL / 365.0,
    )


def test_other_environments_still_consume_canonical_shortage_vector():
    np.testing.assert_allclose(multi_echelon_env.SHORTAGE_PENALTY, config.SHORTAGE_PENALTY)
    np.testing.assert_allclose(single_product_env.SHORTAGE_PENALTY, config.SHORTAGE_PENALTY)


def test_effective_economics_matches_state_and_defaults():
    env = make_env()
    state = env.reset()
    economics = env.effective_economics()

    assert state.shape == (26,)
    assert env.state_dim == state.shape[0]
    assert env.action_dim == config.NUM_PRODUCTS
    assert economics["shortage_penalty_rate"] == pytest.approx(0.10)
    assert economics["annual_carrying_rate"] == pytest.approx(0.20)
    np.testing.assert_allclose(state[15:20], economics["retail_storage_cost_day"] / 50_000.0)
    np.testing.assert_allclose(state[20:25], economics["shortage_penalty"] / 1_000_000.0)


def test_instance_overrides_are_isolated_and_do_not_mutate_globals():
    low = make_env(
        shortage_penalty_rate=0.05,
        annual_carrying_rate=0.12,
        margin_bonus_weight=0.0,
    )
    high = make_env(
        shortage_penalty_rate=0.20,
        annual_carrying_rate=0.30,
        margin_bonus_weight=0.0148,
    )

    low_economics = low.effective_economics()
    high_economics = high.effective_economics()
    assert low_economics["shortage_penalty_rate"] == pytest.approx(0.05)
    assert high_economics["shortage_penalty_rate"] == pytest.approx(0.20)
    assert low_economics["annual_carrying_rate"] == pytest.approx(0.12)
    assert high_economics["annual_carrying_rate"] == pytest.approx(0.30)
    assert low_economics["margin_bonus_weight"] == pytest.approx(0.0)
    assert high_economics["margin_bonus_weight"] == pytest.approx(0.0148)
    np.testing.assert_allclose(config.SHORTAGE_PENALTY, config.PURCHASE_COST * 0.10)
    np.testing.assert_allclose(
        config.RETAIL_STORAGE_COST_DAY,
        config.PURCHASE_COST * 0.20 / 365.0,
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("shortage_penalty_rate", -0.01),
        ("shortage_penalty_rate", np.nan),
        ("annual_carrying_rate", -0.01),
        ("annual_carrying_rate", np.inf),
        ("margin_bonus_weight", -0.01),
        ("margin_bonus_weight", np.nan),
    ],
)
def test_invalid_economic_overrides_are_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        make_env(**{name: value})


def test_shortage_cost_per_product_reconciles_with_scalar():
    env = make_env(shortage_penalty_rate=0.05)
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS, dtype=np.float32))

    shortage_units = np.asarray(info["stockout_units_pp"])
    shortage_cost = np.asarray(info["shortage_cost_pp"])
    assert shortage_cost.shape == (config.NUM_PRODUCTS,)
    assert np.all(shortage_cost >= 0)
    np.testing.assert_allclose(
        shortage_cost,
        shortage_units * config.PURCHASE_COST * 0.05,
        rtol=1e-6,
    )
    assert shortage_cost.sum() == pytest.approx(info["shortage"], rel=1e-6)


def test_zero_shortage_has_zero_per_product_shortage_cost():
    env = make_env()
    env.inventory = config.MAX_CAPACITY.copy()
    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS, dtype=np.float32))
    np.testing.assert_allclose(info["shortage_cost_pp"], np.zeros(config.NUM_PRODUCTS))
    assert info["shortage"] == pytest.approx(0.0)


def test_after_order_inventory_and_footprint_are_same_snapshot():
    env = make_env()
    _, _, _, info = env.step(np.array([10, 8, 3, 8, 20], dtype=np.float32))
    inventory = np.asarray(info["inventory_after_order"])
    footprint = np.asarray(info["inventory_footprint_after_order"])

    assert inventory.shape == (config.NUM_PRODUCTS,)
    np.testing.assert_allclose(footprint, inventory * RETAIL_FOOTPRINT_M2)
    assert footprint.sum() == pytest.approx(info["retail_m2_after_order"], rel=1e-6)


@pytest.mark.parametrize(
    "order",
    [
        np.zeros(config.NUM_PRODUCTS, dtype=np.float32),
        config.MAX_ORDER.copy() * 5,
    ],
)
def test_after_order_snapshot_invariant_on_zero_and_clipped_orders(order):
    env = make_env()
    _, _, _, info = env.step(order)
    inventory = np.asarray(info["inventory_after_order"])
    footprint = np.asarray(info["inventory_footprint_after_order"])
    np.testing.assert_allclose(footprint, inventory * RETAIL_FOOTPRINT_M2)
    assert footprint.sum() == pytest.approx(info["retail_m2_after_order"], rel=1e-6)


def test_reward_accounting_uses_effective_economics():
    env = make_env(
        shortage_penalty_rate=0.05,
        annual_carrying_rate=0.12,
        margin_bonus_weight=0.0148,
    )
    _, reward, _, info = env.step(np.array([10, 8, 3, 8, 20], dtype=np.float32))
    expected = (
        info["revenue"]
        - info["procurement"]
        - info["storage"]
        - info["shortage"]
        + info["margin_bonus"]
        - info["reward_shaping_penalty"]
    ) * config.REWARD_SCALE
    assert reward == pytest.approx(expected, rel=1e-6)
    assert np.sum(info["per_product_reward"]) == pytest.approx(reward, rel=1e-5)


def test_service_and_inventory_telemetry_reconciles_per_product():
    env = make_env()
    _, _, _, info = env.step(np.array([10, 8, 3, 8, 20], dtype=np.float32))

    demand = np.asarray(info["demand_units_pp"])
    sold = np.asarray(info["sold_units_pp"])
    shortage = np.asarray(info["stockout_units_pp"])
    fill_rate = np.asarray(info["fill_rate_pp"])
    inventory_days = np.asarray(info["inventory_days_pp"])
    stockout_days = np.asarray(info["stockout_days_pp"])

    np.testing.assert_allclose(demand, sold + shortage)
    np.testing.assert_allclose(
        fill_rate,
        np.divide(sold, demand, out=np.ones_like(sold), where=demand > 0),
    )
    assert info["fill_rate_total"] == pytest.approx(sold.sum() / demand.sum())
    assert sold.sum() == pytest.approx(info["sold_units"])
    assert np.all(inventory_days >= 0)
    assert np.all((stockout_days >= 0) & (stockout_days <= 7))
    assert info["service_target_fill_rate"] == pytest.approx(config.TARGET_FILL_RATE)
    assert info["target_max_inventory_days"] == pytest.approx(
        config.TARGET_MAX_END_INVENTORY_DAYS
    )


def test_two_replenishments_reuse_fixed_area_without_increasing_25m2_cap():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    _, _, _, info = env.step(np.array([0, 0, 0, 0, 50], dtype=np.float32))

    np.testing.assert_allclose(info["order_qty_initial"], [0, 0, 0, 0, 50])
    np.testing.assert_allclose(info["order_qty_midweek"], [0, 0, 0, 0, 50])
    np.testing.assert_allclose(info["order_qty"], [0, 0, 0, 0, 100])
    assert info["replenishments_per_week"] == 2
    assert info["replenishment_days"] == [0, 3]
    assert info["retail_m2_after_order"] <= RETAIL_STORE_AREA_M2
    assert info["retail_m2_after_midweek_order"] <= RETAIL_STORE_AREA_M2
    assert info["retail_m2_peak_after_replenishment"] <= RETAIL_STORE_AREA_M2
    assert info["stockout_units"] == 0


def test_procurement_reconciles_with_both_deliveries():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    _, _, _, info = env.step(np.array([0, 0, 0, 0, 50], dtype=np.float32))

    expected = np.sum(
        np.asarray(info["order_qty"])
        * config.PURCHASE_COST
        * config.PROCUREMENT_WEIGHT
    )
    assert info["procurement"] == pytest.approx(expected)


def test_aggregate_tail_penalty_is_zero_at_or_below_weekly_target():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 4]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    _, _, _, info = env.step(np.zeros(config.NUM_PRODUCTS, dtype=np.float32))

    assert info["stockout_units"] == 28
    assert info["weekly_stockout_target_units"] == 30
    assert info["service_excess_penalty"] == pytest.approx(0.0)
    np.testing.assert_allclose(info["service_excess_penalty_pp"], 0.0)
    assert info["service_fill_gap_penalty"] > 0


def test_service_tail_penalty_grows_quadratically_above_weekly_target():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    _, reward, _, info = env.step(np.zeros(config.NUM_PRODUCTS, dtype=np.float32))

    excess = info["stockout_units"] - config.WEEKLY_STOCKOUT_TARGET_UNITS
    expected_penalty = (
        np.mean(config.SHORTAGE_PENALTY)
        * config.SERVICE_EXCESS_PENALTY_RATE
        / config.SHORTAGE_PENALTY_RATE
        * excess**2
        / config.WEEKLY_STOCKOUT_TARGET_UNITS
    )
    assert info["service_excess_penalty"] == pytest.approx(expected_penalty)
    assert np.sum(info["service_excess_penalty_pp"]) == pytest.approx(expected_penalty)
    expected_reward = (
        info["revenue"]
        - info["procurement"]
        - info["storage"]
        - info["shortage"]
        + info["margin_bonus"]
        - info["reward_shaping_penalty"]
    ) * config.REWARD_SCALE
    assert reward == pytest.approx(expected_reward)
    assert np.sum(info["per_product_reward"]) == pytest.approx(reward, rel=1e-5)


def test_per_sku_fill_gap_penalty_is_zero_when_warning_fill_rate_is_met():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    _, _, _, info = env.step(np.array([0, 0, 0, 0, 50], dtype=np.float32))

    assert info["fill_rate_pp"][-1] >= config.WARNING_FILL_RATE
    assert info["service_fill_gap_penalty"] == pytest.approx(0.0)
    np.testing.assert_allclose(info["service_fill_gap_penalty_pp"], 0.0)


def test_inventory_excess_penalty_is_zero_within_two_day_target():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, _, _, info = env.step(np.array([0, 0, 0, 0, 35], dtype=np.float32))

    assert info["stockout_units"] == 0
    assert info["inventory_excess_penalty"] == pytest.approx(0.0)
    np.testing.assert_allclose(info["inventory_excess_penalty_pp"], 0.0)


def test_inventory_excess_penalty_is_positive_above_two_day_target():
    env = WeeklyRetailEnv(ConstantDemandGenerator([0, 0, 0, 0, 10]))
    env.inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    _, reward, _, info = env.step(np.array([0, 0, 0, 0, 50], dtype=np.float32))

    assert info["inventory_after"][-1] > 20
    assert info["inventory_excess_penalty"] > 0
    assert np.sum(info["reward_shaping_penalty_pp"]) == pytest.approx(
        info["reward_shaping_penalty"], rel=1e-5
    )
    assert np.sum(info["per_product_reward"]) == pytest.approx(reward, rel=1e-5)
