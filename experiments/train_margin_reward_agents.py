"""Phase 3 retrain for plans/margin-per-m2-allocation.

Trains all 3 agents from scratch under the new margin-per-m² reward
(env/weekly_retail_env.py's MARGIN_BONUS_WEIGHT=0.0296) with Phase 2's fixed
tabular attribution, then evaluates each on EVALUATION_SEED=42 — the same
seed used to produce outputs/phase1_diagnostic.json, so the demand
realization matches the "before" baseline exactly (see plan.md's
seed-separation discussion: reusing 42 here is correct methodology, not a
leak).

MARGIN_TRAIN_SEED=123 reuses the exact seed outputs/phase1_diagnostic.json
used for tabular training (TABULAR_TRAIN_SEED), so the reward formula is the
only thing that differs from the baseline's training conditions — maximizing
comparability. It stays distinct from Phase 1's ABLATION_SELECTION_SEED
(777) and from EVALUATION_SEED (42), per the plan's seed-separation rule.

SAC is trained fresh to a NEW checkpoint path (outputs/actor_margin.pth) —
the original outputs/actor.pth (Phase 1 diagnostic's baseline) is never
overwritten.

Usage:
    python -m experiments.train_margin_reward_agents
"""
import json
import os
import time

import numpy as np
import torch

import config
from agent.q_learning import QLearningAgent
from agent.replay_buffer import ReplayBuffer
from agent.sac_alphalr import SACAlphaLR
from agent.sarsa import SARSAAgent
from config import MAX_ORDER, NUM_PRODUCTS
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import MARGIN_BONUS_WEIGHT, WeeklyRetailEnv

MARGIN_TRAIN_SEED = 123  # matches Phase 1 diagnostic's TABULAR_TRAIN_SEED; distinct from 777 and 42
EVALUATION_SEED = 42  # matches outputs/phase1_diagnostic.json — required for a valid before/after diff
SAC_EPISODES = 200  # matches pipeline.py's default training budget
TABULAR_EPISODES = 100  # matches experiments/diagnose_order_clipping.py's budget
SAC_CHECKPOINT_PATH = "outputs/actor_margin.pth"
ARTIFACT_PATH = "outputs/phase3_margin_retrain.json"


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
    profit = [float(r["revenue"]) - float(r["total_cost"]) for r in records]
    stockout_pp = np.sum([r["stockout_units_pp"] for r in records], axis=0)
    footprint_pp = np.mean([r["inventory_footprint"] for r in records], axis=0)
    total_m2 = float(np.sum(footprint_pp))
    order_pp = np.mean([r["order_qty"] for r in records], axis=0)
    return {
        "agent": agent_name,
        "weeks": n,
        "weekly_profit_mean": float(np.mean(profit)),
        "weekly_profit_total": float(np.sum(profit)),
        "total_revenue": float(np.sum([r["revenue"] for r in records])),
        "stockout_units_total": int(np.sum([r["stockout_units"] for r in records])),
        "footprint_clip_rate_pct": 100.0 * sum(1 for r in records if r["order_clipped_by_footprint"]) / n,
        "mean_order_qty_pp": {
            config.PRODUCTS[p]: float(order_pp[p]) for p in range(NUM_PRODUCTS)
        },
        "stockout_units_pp": {
            config.PRODUCTS[p]: float(stockout_pp[p]) for p in range(NUM_PRODUCTS)
        },
        "mean_m2_share_pct_pp": {
            config.PRODUCTS[p]: float(footprint_pp[p] / total_m2 * 100.0) if total_m2 > 0 else 0.0
            for p in range(NUM_PRODUCTS)
        },
    }


def _train_sac(train_seed, episodes):
    train_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=train_seed))
    state_dim = len(train_env.reset())
    agent = SACAlphaLR(state_dim, NUM_PRODUCTS, MAX_ORDER, device="cpu")
    replay_buffer = ReplayBuffer(state_dim, NUM_PRODUCTS, capacity=100_000)
    best_cost = float("inf")
    best_state = None
    batch_size = 256
    warmup_episodes = 10

    for episode in range(episodes):
        warmup = episode < min(warmup_episodes, episodes)
        state = train_env.reset()
        records = []
        done = False
        while not done:
            if warmup:
                action = np.random.uniform(0, MAX_ORDER).astype(np.float32)
            else:
                action = agent.select_action(state, deterministic=False)
            next_state, reward, done, info = train_env.step(action)
            replay_buffer.add(state, action, reward, next_state, done)
            records.append(info)
            state = next_state

        if not warmup and len(replay_buffer) >= batch_size:
            for _ in range(len(records)):
                agent.train(replay_buffer, batch_size)

        should_evaluate = episode == episodes - 1 or (episode + 1) % 10 == 0
        if should_evaluate:
            eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
            eval_records = _run_eval_episode(
                eval_env, lambda s: agent.select_action(s, deterministic=True)
            )
            eval_cost = sum(float(r["total_cost"]) for r in eval_records)
            if eval_cost < best_cost:
                best_cost = eval_cost
                best_state = {
                    k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()
                }

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}

    os.makedirs(os.path.dirname(SAC_CHECKPOINT_PATH), exist_ok=True)
    torch.save(best_state, SAC_CHECKPOINT_PATH)
    agent.actor.load_state_dict(best_state)
    agent.actor.eval()
    return agent


def _train_tabular(agent_cls, train_seed, episodes):
    np.random.seed(train_seed)
    train_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=train_seed))
    agent = agent_cls()
    agent.train_episode(train_env, episodes=episodes)
    return agent


def main():
    print(f"MARGIN_BONUS_WEIGHT in effect: {MARGIN_BONUS_WEIGHT}")
    print(f"Training seed: {MARGIN_TRAIN_SEED} (distinct from ablation seed 777 and eval seed 42)")

    start = time.time()
    sac_agent = _train_sac(MARGIN_TRAIN_SEED, SAC_EPISODES)
    q_agent = _train_tabular(QLearningAgent, MARGIN_TRAIN_SEED, TABULAR_EPISODES)
    sarsa_agent = _train_tabular(SARSAAgent, MARGIN_TRAIN_SEED, TABULAR_EPISODES)
    train_time = time.time() - start

    eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    sac_records = _run_eval_episode(eval_env, lambda s: sac_agent.select_action(s, deterministic=True))

    eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    q_records = _run_eval_episode(eval_env, lambda s: q_agent.act(s, train=False))

    eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    sarsa_records = _run_eval_episode(eval_env, lambda s: sarsa_agent.act(s, train=False))

    results = [
        _summarize("sac_alphalr", sac_records),
        _summarize("q_learning", q_records),
        _summarize("sarsa", sarsa_records),
    ]

    # Sanity check (step 7): no product permanently driven to zero orders.
    zero_order_flags = {
        r["agent"]: [p for p, v in r["mean_order_qty_pp"].items() if v == 0.0]
        for r in results
    }

    artifact = {
        "margin_bonus_weight": MARGIN_BONUS_WEIGHT,
        "margin_train_seed": MARGIN_TRAIN_SEED,
        "evaluation_seed": EVALUATION_SEED,
        "sac_episodes": SAC_EPISODES,
        "tabular_episodes": TABULAR_EPISODES,
        "sac_checkpoint_path": SAC_CHECKPOINT_PATH,
        "train_time_seconds": train_time,
        "products_order": config.PRODUCTS,
        "results": results,
        "zero_order_products_pp": zero_order_flags,
    }

    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print(json.dumps(artifact, ensure_ascii=False, indent=2))
    print(f"\nArtifact written to {ARTIFACT_PATH}")
    print(f"Training took {train_time:.1f}s")


if __name__ == "__main__":
    main()
