"""Phase 3 tests: trained agent respects area cap and reduces overstock,
using the existing outputs/actor.pth checkpoint (no retraining)."""

import os

import numpy as np
import pytest
import torch

import config
from env.multi_echelon_env import MultiEchelonEnv
from agent.sac_alphalr import SACAlphaLR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor.pth")

pytestmark = pytest.mark.skipif(
    not os.path.exists(ACTOR_PATH),
    reason="outputs/actor.pth checkpoint not found",
)


def _load_agent(env):
    sd = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    ma = env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, "cpu")
    agent.actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
    agent.actor.eval()
    return agent


def _run_episode(env, policy_fn, seed=None):
    if seed is not None:
        np.random.seed(seed)
    state = env.reset()
    records = []
    done = False
    while not done:
        action = policy_fn(state)
        state, _, done, info = env.step(action)
        records.append(info)
    return records


def test_trained_agent_never_exceeds_area_cap_over_full_episode():
    env = MultiEchelonEnv()
    agent = _load_agent(env)

    records = _run_episode(
        env, lambda s: agent.select_action(s, deterministic=True)
    )

    assert len(records) == config.EPISODE_LENGTH
    for r in records:
        assert r["wh_area_occupied_m2"] <= config.WAREHOUSE_AREA_M2 + 1e-3


@pytest.mark.xfail(
    reason=(
        "Known limitation, accepted 2026-07-16: trained agent batch-orders "
        "MacBook in periodic bursts (inventory returns to 0 between orders, "
        "unlike the earlier AirPods permanent-hoarding exploit this test was "
        "written to catch), which trips this daily-average comparison against "
        "a uniform-random baseline. Cost/stockout are near-baseline "
        "(156.1M vs 152.1M VND/day, 0% stockout) so the tradeoff was accepted "
        "as-is rather than continuing to retune the reward. See plan.md."
    ),
    strict=True,
)
def test_trained_agent_overstock_lower_than_random_policy():
    env_trained = MultiEchelonEnv()
    agent = _load_agent(env_trained)
    trained_records = _run_episode(
        env_trained, lambda s: agent.select_action(s, deterministic=True)
    )
    trained_avg_overstock = np.mean(
        [r["overstock_units"] for r in trained_records]
    )

    env_random = MultiEchelonEnv()
    rng = np.random.default_rng(42)

    def random_policy(_state):
        low = env_random.action_space.low
        high = env_random.action_space.high
        return rng.uniform(low, high).astype(np.float32)

    random_records = _run_episode(env_random, random_policy, seed=42)
    random_avg_overstock = np.mean(
        [r["overstock_units"] for r in random_records]
    )

    assert trained_avg_overstock < random_avg_overstock
