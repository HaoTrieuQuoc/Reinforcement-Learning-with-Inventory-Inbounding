"""Kiểm tra các tham số sức chứa kho nhiều tầng."""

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


def test_initial_and_target_buffer_fit_total_warehouse_capacity():
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER
        * config.AVG_DAILY_DEMAND
        * config.REPLENISHMENT_CYCLE_DAYS
    )

    initial_cartons = np.sum(WAREHOUSE_INITIAL / config.UNITS_PER_CARTON)
    target_cartons = np.sum(target_buffer / config.UNITS_PER_CARTON)

    assert np.all(target_buffer > 0)
    assert initial_cartons <= config.TOTAL_WAREHOUSE_CARTONS
    assert target_cartons <= config.TOTAL_WAREHOUSE_CARTONS
