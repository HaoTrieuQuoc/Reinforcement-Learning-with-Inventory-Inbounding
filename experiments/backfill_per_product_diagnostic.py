"""Phase 3 step 6a backfill for plans/margin-per-m2-allocation.

`outputs/phase1_diagnostic.json` only recorded aggregate metrics — no
per-product shortage or per-product m²-share fields exist there, so Phase 4
would have no "before" number to diff the new per-product data against.

This script reproduces the exact same evaluation protocol as
`experiments/diagnose_order_clipping.py` (same checkpoint `outputs/actor.pth`,
same `TABULAR_TRAIN_SEED=123`, same `EVALUATION_SEED=42`) and adds the new
per-product fields (`stockout_units_pp`, per-product m² share). It does NOT
retrain anything new and does NOT touch `outputs/actor.pth` or the original
`outputs/phase1_diagnostic.json`.

CAVEAT (discovered while producing the checked-in
outputs/phase1_diagnostic_per_product_backfill.json): the `sac_alphalr`
result from this script is a valid "before" — it replays the original frozen
checkpoint's actions, which don't depend on the reward formula. The
`q_learning`/`sarsa` results from running this script AS-IS are NOT a valid
"before" once Phase 1/2's reward-shaping and attribution-fix code has
landed, because those agents are retrained from scratch here and the
training reward they see is whatever the current `env/weekly_retail_env.py`
computes — i.e. already including the margin bonus. The checked-in backfill
artifact's `q_learning`/`sarsa` numbers were instead produced by temporarily
`git stash`-ing the Phase 1/2 changes, running just those two agents under
the original code, then restoring the stash — a one-off manual step, not
something this script automates. If this script is re-run later, its
tabular rows will reflect "after" behavior, not "before".

Usage:
    python experiments/backfill_per_product_diagnostic.py
"""
import json
import os

import numpy as np
import torch

import config
from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent
from agent.sac_alphalr import SACAlphaLR
from config import MAX_ORDER, NUM_PRODUCTS
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import RETAIL_FOOTPRINT_M2, WeeklyRetailEnv

EVALUATION_SEED = 42  # matches outputs/phase1_diagnostic.json's evaluation seed
TABULAR_TRAIN_SEED = 123  # matches outputs/phase1_diagnostic.json's tabular training seed
SAC_CHECKPOINT_PATH = "outputs/actor.pth"  # original baseline checkpoint, unmodified
ARTIFACT_PATH = "outputs/phase1_diagnostic_per_product_backfill.json"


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
    stockout_pp = np.sum([r["stockout_units_pp"] for r in records], axis=0)
    footprint_pp = np.mean([r["inventory_footprint"] for r in records], axis=0)
    total_m2 = float(np.sum(footprint_pp))
    return {
        "agent": agent_name,
        "weeks": n,
        "stockout_units_pp": {
            config.PRODUCTS[p]: float(stockout_pp[p]) for p in range(NUM_PRODUCTS)
        },
        "mean_m2_used_pp": {
            config.PRODUCTS[p]: float(footprint_pp[p]) for p in range(NUM_PRODUCTS)
        },
        "mean_m2_share_pct_pp": {
            config.PRODUCTS[p]: float(footprint_pp[p] / total_m2 * 100.0) if total_m2 > 0 else 0.0
            for p in range(NUM_PRODUCTS)
        },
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

    artifact = {
        "note": (
            "Supplementary 'before' backfill for per-product fields missing "
            "from outputs/phase1_diagnostic.json. Same checkpoint/seeds/"
            "training protocol as the original diagnostic; does not "
            "overwrite it."
        ),
        "evaluation_seed": EVALUATION_SEED,
        "tabular_train_seed": TABULAR_TRAIN_SEED,
        "sac_checkpoint_path": SAC_CHECKPOINT_PATH,
        "products_order": config.PRODUCTS,
        "footprint_m2_pp": {
            config.PRODUCTS[p]: float(RETAIL_FOOTPRINT_M2[p]) for p in range(NUM_PRODUCTS)
        },
        "results": results,
    }

    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print(json.dumps(artifact, ensure_ascii=False, indent=2))
    print(f"\nArtifact written to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
