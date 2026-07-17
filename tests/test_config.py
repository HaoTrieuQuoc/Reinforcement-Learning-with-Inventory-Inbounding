"""Phase 1 tests: carton-based warehouse capacity config values."""

import numpy as np

import config
from env.multi_echelon_env import WAREHOUSE_INITIAL


def test_units_per_carton_length_matches_num_products():
    assert len(config.UNITS_PER_CARTON) == config.NUM_PRODUCTS
    assert np.all(config.UNITS_PER_CARTON > 0)


def test_buffer_multiplier_length_matches_num_products():
    assert len(config.BUFFER_MULTIPLIER) == config.NUM_PRODUCTS


def test_overstock_weight_length_matches_num_products():
    assert len(config.OVERSTOCK_WEIGHT) == config.NUM_PRODUCTS


def test_avg_daily_demand_length_matches_num_products():
    assert len(config.AVG_DAILY_DEMAND) == config.NUM_PRODUCTS


def test_total_warehouse_cartons_is_positive_scalar():
    assert np.isscalar(config.TOTAL_WAREHOUSE_CARTONS) or isinstance(
        config.TOTAL_WAREHOUSE_CARTONS, (int, float)
    )
    assert config.TOTAL_WAREHOUSE_CARTONS > 0


def test_replenishment_cycle_days_is_positive_scalar():
    assert isinstance(config.REPLENISHMENT_CYCLE_DAYS, (int, float))
    assert config.REPLENISHMENT_CYCLE_DAYS > 0


def test_target_buffer_within_2x_of_warehouse_initial():
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER
        * config.AVG_DAILY_DEMAND
        * config.REPLENISHMENT_CYCLE_DAYS
    )

    for i in range(config.NUM_PRODUCTS):
        assert target_buffer[i] <= 2 * WAREHOUSE_INITIAL[i], (
            f"product {i}: target_buffer={target_buffer[i]} "
            f"> 2x WAREHOUSE_INITIAL={WAREHOUSE_INITIAL[i]}"
        )
        assert WAREHOUSE_INITIAL[i] <= 2 * target_buffer[i], (
            f"product {i}: WAREHOUSE_INITIAL={WAREHOUSE_INITIAL[i]} "
            f"> 2x target_buffer={target_buffer[i]}"
        )
