"""Kiểm tra dữ liệu nền mà Dashboard tuần sử dụng để hiển thị."""

import os

import numpy as np
import pytest
import torch

import config
from agent.sac_alphalr import SACAlphaLR
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import (
    RETAIL_FOOTPRINT_M2,
    RETAIL_STORE_AREA_M2,
    WeeklyRetailEnv,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor_service.pth")


def _allocated_m2():
    """Phân bổ diện tích tham chiếu theo nhu cầu tuần của từng sản phẩm."""
    weekly_demand_m2 = (
        np.asarray(config.BUSINESS_CONFIG["normal_daily_demand"], dtype=np.float32)
        * 7
        * RETAIL_FOOTPRINT_M2
    )
    return RETAIL_STORE_AREA_M2 * weekly_demand_m2 / np.sum(weekly_demand_m2)


def _load_agent(env):
    state_dim = len(env.reset())
    agent = SACAlphaLR(
        state_dim,
        config.NUM_PRODUCTS,
        config.MAX_ORDER,
        "cpu",
        service_projection=True,
    )
    agent.actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
    agent.actor.eval()
    return agent


def _run_sim(weeks):
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=42))
    agent = _load_agent(env)
    state = env.reset()
    records = []
    done = False
    while not done and len(records) < weeks:
        action = agent.select_action(state, deterministic=True)
        state, _, done, info = env.step(action)
        records.append({
            "week": len(records) + 1,
            "total_cost": float(info["total_cost"]),
            "inventory_after": np.asarray(info["inventory_after"]),
            "inventory_footprint": np.asarray(info["inventory_footprint"]),
            "retail_m2_used": float(info["retail_m2_used"]),
        })
    return records


@pytest.mark.skipif(not os.path.exists(ACTOR_PATH), reason="Thiếu checkpoint SAC")
def test_per_product_footprint_matches_total_used_area():
    record = _run_sim(10)[5]
    assert np.sum(record["inventory_footprint"]) == pytest.approx(
        record["retail_m2_used"], abs=1e-3
    )


def test_allocated_area_sums_to_store_area():
    allocated = _allocated_m2()
    assert len(allocated) == config.NUM_PRODUCTS
    assert np.all(allocated > 0)
    assert np.sum(allocated) == pytest.approx(RETAIL_STORE_AREA_M2, abs=1e-4)


@pytest.mark.skipif(not os.path.exists(ACTOR_PATH), reason="Thiếu checkpoint SAC")
@pytest.mark.parametrize("weeks", [1, 10, 52])
def test_run_sim_smoke(weeks):
    records = _run_sim(weeks)
    assert len(records) == weeks
    for record in records:
        assert len(record["inventory_after"]) == config.NUM_PRODUCTS
        assert record["retail_m2_used"] >= 0
        assert record["retail_m2_used"] <= RETAIL_STORE_AREA_M2 + 1e-3
