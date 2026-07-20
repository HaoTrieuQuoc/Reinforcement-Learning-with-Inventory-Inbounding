"""Phase 1 diagnostic gate for plans/space-utilization-reward.

Measures, under the CURRENT (unmodified) reward, whether MAX_ORDER or the
store-footprint scaling branch in WeeklyRetailEnv.step() is already binding
often enough that reward shaping alone could never reach an 80-90% post-order
utilization band. Must be run — and its artifact reviewed — before any reward
code changes (see plans/space-utilization-reward/phase-02-reward-shaping.md
step 0, which gates on this artifact's clip_rate_pct being <= 10%).

Usage:
    python experiments/diagnose_order_clipping.py
"""
import json
import os

import numpy as np
import torch

from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent
from agent.sac_alphalr import SACAlphaLR
from config import MAX_ORDER, NUM_PRODUCTS
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

EVALUATION_SEED = 42  # same eval seed pipeline.py already uses for SAC checkpoint eval
TABULAR_TRAIN_SEED = 123  # separate from EVALUATION_SEED — governs Q-learning/SARSA training-time exploration
SAC_CHECKPOINT_PATH = "outputs/actor.pth"
ARTIFACT_PATH = "outputs/phase1_diagnostic.json"
BINDING_THRESHOLD_PCT = 10.0


def _run_eval_episode(env, act_fn):
    state = env.reset()
    records = []
    done = False
    while not done:
        action = act_fn(state)
        state, _reward, done, info = env.step(action)
        records.append(info)
    return records


def _summarize(agent_name, records):
    n = len(records)
    max_order_hits = sum(1 for r in records if r["order_clipped_by_max_order"])
    footprint_hits = sum(1 for r in records if r["order_clipped_by_footprint"])
    utilization_pct = [r["retail_m2_pct"] for r in records]
    profit = [float(r["revenue"]) - float(r["total_cost"]) for r in records]
    return {
        "agent": agent_name,
        "weeks": n,
        "max_order_clip_rate_pct": 100.0 * max_order_hits / n,
        "footprint_clip_rate_pct": 100.0 * footprint_hits / n,
        "utilization_pct_mean": float(np.mean(utilization_pct)),
        "utilization_pct_min": float(np.min(utilization_pct)),
        "utilization_pct_max": float(np.max(utilization_pct)),
        "weekly_profit_mean": float(np.mean(profit)),
        "weekly_profit_total": float(np.sum(profit)),
    }


def _diagnose_sac():
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    state_dim = len(env.reset())
    agent = SACAlphaLR(state_dim, NUM_PRODUCTS, MAX_ORDER, device="cpu")
    state_dict = torch.load(SAC_CHECKPOINT_PATH, map_location="cpu")
    agent.actor.load_state_dict(state_dict)
    agent.actor.eval()

    records = _run_eval_episode(
        env, lambda state: agent.select_action(state, deterministic=True)
    )
    return _summarize("sac_alphalr", records)


def _diagnose_tabular(agent_cls, agent_name, train_episodes=100):
    np.random.seed(TABULAR_TRAIN_SEED)
    train_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=TABULAR_TRAIN_SEED))
    agent = agent_cls()
    agent.train_episode(train_env, episodes=train_episodes)

    eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    records = _run_eval_episode(eval_env, lambda state: agent.act(state, train=False))
    return _summarize(agent_name, records)


def main():
    results = [
        _diagnose_sac(),
        _diagnose_tabular(QLearningAgent, "q_learning"),
        _diagnose_tabular(SARSAAgent, "sarsa"),
    ]

    binding = [
        r
        for r in results
        if r["max_order_clip_rate_pct"] > BINDING_THRESHOLD_PCT
        or r["footprint_clip_rate_pct"] > BINDING_THRESHOLD_PCT
    ]

    artifact = {
        "evaluation_seed": EVALUATION_SEED,
        "tabular_train_seed": TABULAR_TRAIN_SEED,
        "binding_threshold_pct": BINDING_THRESHOLD_PCT,
        "results": results,
        "gate_passed": len(binding) == 0,
        "binding_agents": [r["agent"] for r in binding],
    }

    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print(json.dumps(artifact, ensure_ascii=False, indent=2))
    print(f"\nArtifact written to {ARTIFACT_PATH}")
    print(f"Gate passed: {artifact['gate_passed']}")
    if binding:
        print(f"BINDING (>{BINDING_THRESHOLD_PCT}% clip rate): {artifact['binding_agents']}")


if __name__ == "__main__":
    main()
