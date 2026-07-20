"""Kiểm tra checkpoint SAC đang dùng trong bản demo cuối."""

import os

import numpy as np
import pytest
import torch

import config
from agent.sac_alphalr import SACAlphaLR
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv, RETAIL_STORE_AREA_M2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor_service.pth")
ECONOMICS_ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor_economics.pth")
NUM_WEEKS = 52

requires_legacy_checkpoint = pytest.mark.skipif(
    not os.path.exists(ACTOR_PATH),
    reason="Không tìm thấy checkpoint outputs/actor.pth",
)


def _make_env(seed=42):
    return WeeklyRetailEnv(HolidayDemandGenerator(seed=seed))


def _load_agent(env, checkpoint_path=ACTOR_PATH):
    state_dim = len(env.reset())
    agent = SACAlphaLR(
        state_dim,
        config.NUM_PRODUCTS,
        config.MAX_ORDER,
        "cpu",
        service_projection=(checkpoint_path == ACTOR_PATH),
    )
    agent.actor.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    agent.actor.eval()
    return agent


def _run_weeks(env, policy_fn):
    state = env.reset()
    records = []
    done = False
    while not done and len(records) < NUM_WEEKS:
        state, _, done, info = env.step(policy_fn(state))
        records.append(info)
    return records


@requires_legacy_checkpoint
def test_checkpoint_matches_weekly_environment_dimensions():
    env = _make_env()
    agent = _load_agent(env)

    assert agent.actor.fc1.in_features == 26
    assert agent.actor.mean.out_features == config.NUM_PRODUCTS


@requires_legacy_checkpoint
def test_trained_agent_respects_store_area_over_52_weeks():
    env = _make_env()
    agent = _load_agent(env)
    records = _run_weeks(env, lambda state: agent.select_action(state, deterministic=True))

    assert len(records) == NUM_WEEKS
    for record in records:
        assert record["retail_m2_after_order"] <= RETAIL_STORE_AREA_M2 + 1e-3
        assert record["retail_m2_after_midweek_order"] <= RETAIL_STORE_AREA_M2 + 1e-3
        assert np.all(np.asarray(record["inventory_after"]) >= 0)


@pytest.mark.skipif(
    not os.path.exists(ECONOMICS_ACTOR_PATH),
    reason=(
        "Checkpoint cũ dùng economics trước hiệu chỉnh; gate hiệu năng sẽ chạy "
        "sau Phase 5 tạo outputs/actor_economics.pth"
    ),
)
def test_calibrated_agent_cost_lower_than_seeded_random_baseline():
    trained_env = _make_env(42)
    agent = _load_agent(trained_env, ECONOMICS_ACTOR_PATH)
    trained = _run_weeks(
        trained_env, lambda state: agent.select_action(state, deterministic=True)
    )

    random_env = _make_env(42)
    rng = np.random.default_rng(42)
    random_records = _run_weeks(
        random_env, lambda _state: rng.uniform(0, config.MAX_ORDER)
    )

    assert sum(record["total_cost"] for record in trained) < sum(
        record["total_cost"] for record in random_records
    )
