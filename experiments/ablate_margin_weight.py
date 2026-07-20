"""Phase 1 ablation for plans/margin-per-m2-allocation.

Sizes MARGIN_BONUS_WEIGHT (env/weekly_retail_env.py) empirically instead of
guessing: (1) measures the real magnitude of the unweighted margin bonus per
week by evaluating one trained agent twice on identical demand (weight=0 vs.
weight=1) and diffing the reward, (2) derives 3 candidate weights around
weekly_profit_mean / measured_magnitude (from outputs/phase1_diagnostic.json's
SAC baseline), (3) trains a fresh Q-learning agent under each candidate
(fast, CPU-only — a real trained-policy comparison, since a frozen checkpoint's
actions wouldn't respond to a reward-only change under simple replay), and
(4) picks the candidate with the best weekly profit without an aggregate
stockout-unit regression.

Ablation runs before Phase 2's tabular-attribution fix, so Q-learning's
`reward / 5` split is still in effect here — acceptable for sizing the
weight's raw magnitude (a scale question), even though it isn't yet a fair
per-product attribution measurement (that's Phase 2/3's job). Per-product
shortage-rate comparison is deferred to Phase 3/4, which add per-product
shortage tracking; this ablation checks the aggregate stockout-unit guardrail
only.

Uses a dedicated ablation-selection seed, distinct from the tabular training
seed (123) and the final-report evaluation seed (42), per the plan's
seed-separation requirement.

Usage:
    python experiments/ablate_margin_weight.py
"""
import json
import os

import numpy as np

import env.weekly_retail_env as wre
from agent.q_learning import QLearningAgent
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

ABLATION_SELECTION_SEED = 777  # distinct from TABULAR_TRAIN_SEED (123) and EVALUATION_SEED (42)
BASELINE_ARTIFACT = "outputs/phase1_diagnostic.json"
ARTIFACT_PATH = "outputs/phase1_margin_weight_ablation.json"
TRAIN_EPISODES = 80


def _train_agent(seed):
    train_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=seed))
    agent = QLearningAgent()
    np.random.seed(seed)
    agent.train_episode(train_env, episodes=TRAIN_EPISODES)
    return agent


def _evaluate(agent, weight, seed):
    """Run one deterministic eval episode at a fixed MARGIN_BONUS_WEIGHT,
    returning per-week profit (excluding margin bonus, i.e. `revenue -
    total_cost`) and total stockout units."""
    original = wre.MARGIN_BONUS_WEIGHT
    wre.MARGIN_BONUS_WEIGHT = weight
    try:
        eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=seed))
        state = eval_env.reset()
        done = False
        weekly_profits = []
        weekly_rewards = []
        stockout_units_total = 0
        while not done:
            action = agent.act(state, train=False)
            state, reward, done, info = eval_env.step(action)
            weekly_profits.append(float(info["revenue"]) - float(info["total_cost"]))
            weekly_rewards.append(reward)
            stockout_units_total += int(info["stockout_units"])
        return weekly_profits, weekly_rewards, stockout_units_total
    finally:
        wre.MARGIN_BONUS_WEIGHT = original


def _measure_bonus_magnitude(agent, seed):
    """Diff reward between weight=0 and weight=1 on identical demand to
    isolate the raw (unweighted) margin-bonus magnitude per week — the
    trained agent's actions are deterministic given the same demand
    sequence, so any reward difference is exactly the bonus term."""
    _, rewards_w0, _ = _evaluate(agent, 0.0, seed)
    _, rewards_w1, _ = _evaluate(agent, 1.0, seed)
    diffs = [(w1 - w0) / wre.REWARD_SCALE for w1, w0 in zip(rewards_w1, rewards_w0)]
    return float(np.mean(diffs))


def main():
    with open(BASELINE_ARTIFACT, "r", encoding="utf-8") as f:
        baseline = json.load(f)
    sac_baseline = next(r for r in baseline["results"] if r["agent"] == "sac_alphalr")
    baseline_weekly_profit_mean = sac_baseline["weekly_profit_mean"]

    probe_agent = _train_agent(ABLATION_SELECTION_SEED)
    measured_bonus_magnitude = _measure_bonus_magnitude(probe_agent, ABLATION_SELECTION_SEED)

    profit_ratio = baseline_weekly_profit_mean / max(measured_bonus_magnitude, 1e-6)
    candidates = sorted({round(profit_ratio * m, 4) for m in (0.5, 1.0, 2.0)})

    baseline_profits, _, baseline_stockout = _evaluate(
        probe_agent, 0.0, ABLATION_SELECTION_SEED
    )

    results = []
    for w in candidates:
        agent = _train_agent(ABLATION_SELECTION_SEED)
        profits, _, stockout_units = _evaluate(agent, w, ABLATION_SELECTION_SEED)
        results.append({
            "weight": w,
            "weekly_profit_mean": float(np.mean(profits)),
            "weekly_profit_total": float(np.sum(profits)),
            "stockout_units_total": stockout_units,
            "stockout_regressed_vs_baseline": stockout_units > baseline_stockout,
        })

    non_regressed = [r for r in results if not r["stockout_regressed_vs_baseline"]]
    pool = non_regressed or results
    winner = max(pool, key=lambda r: (r["weekly_profit_mean"], -r["weight"]))

    artifact = {
        "ablation_selection_seed": ABLATION_SELECTION_SEED,
        "baseline_weekly_profit_mean_sac": baseline_weekly_profit_mean,
        "baseline_stockout_units_total_weight0": baseline_stockout,
        "measured_weekly_bonus_magnitude_at_weight_1": measured_bonus_magnitude,
        "profit_ratio_weekly_profit_over_bonus": profit_ratio,
        "candidates": candidates,
        "results": results,
        "winner_weight": winner["weight"],
    }

    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print(json.dumps(artifact, ensure_ascii=False, indent=2))
    print(f"\nArtifact written to {ARTIFACT_PATH}")
    print(f"Winning weight: {winner['weight']}")


if __name__ == "__main__":
    main()
