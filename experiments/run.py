import os
import sys
import json
import time
import argparse

import torch
import numpy as np

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), ".."
))

from config import *
from env.inventory_env import InventoryEnv
from env.multi_echelon_env import MultiEchelonEnv
from env.perishable_env import PerishableInventoryEnv
from env.stochastic_env import StochasticSupplyEnv
from agent.sac_alphalr import SACAlphaLR
from agent.replay_buffer import ReplayBuffer
from experiments.logger import ExperimentLogger


ENV_REGISTRY = {
    "baseline": (
        "Single-Echelon (Original)",
        lambda: InventoryEnv()
    ),
    "multi_echelon": (
        "Multi-Echelon (2-Tier)",
        lambda: MultiEchelonEnv()
    ),
    "perishable": (
        "Perishable Inventory",
        lambda: PerishableInventoryEnv()
    ),
    "stochastic": (
        "Stochastic Supply",
        lambda: StochasticSupplyEnv()
    ),
}


ACTION_BOUNDS = {
    "baseline": MAX_ORDER,
    "multi_echelon": np.concatenate([
        MAX_ORDER * 3, MAX_ORDER
    ]).astype(np.float32),
    "perishable": MAX_ORDER,
    "stochastic": MAX_ORDER,
}


def train_environment(
    env_name,
    env_fn,
    env_config,
    seed=42,
    episodes=200,
    start_steps=500,
    batch_size=256,
    device="cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_fn()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = ACTION_BOUNDS.get(
        env_name, MAX_ORDER
    )

    agent = SACAlphaLR(
        state_dim, action_dim, max_action, device
    )

    buffer = ReplayBuffer(state_dim, action_dim)

    logger = ExperimentLogger(env_name, env_config)

    total_steps = 0
    best_avg_cost = float("inf")
    train_start = time.time()

    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        episode_stockout = 0
        steps_in_episode = 0
        done = False

        while not done:
            if total_steps < start_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)

            next_state, reward, done, info = env.step(action)

            buffer.add(state, action, reward, next_state, done)
            state = next_state

            episode_reward += reward
            episode_cost += info.get("total_cost", 0)
            episode_stockout += info.get("stockout_ratio", 0)

            total_steps += 1
            steps_in_episode += 1

            if len(buffer) > batch_size:
                metrics = agent.train(buffer, batch_size)
                logger.log_training(
                    metrics["critic_loss"],
                    metrics["actor_loss"],
                    metrics["alpha_loss"],
                    metrics["alpha"],
                )

        avg_stockout = (
            episode_stockout / max(steps_in_episode, 1)
        )

        avg_cost = episode_cost / max(steps_in_episode, 1)
        if avg_cost < best_avg_cost and episode > episodes // 2:
            best_avg_cost = avg_cost
            os.makedirs(
                "models/experiments", exist_ok=True
            )
            torch.save(
                agent.actor.state_dict(),
                f"models/experiments/{env_name}_actor.pth",
            )

        logger.log_episode(
            episode_reward, episode_cost, avg_stockout
        )

        if (episode + 1) % 20 == 0:
            elapsed = time.time() - train_start
            print(
                f"[{env_name:15s}] "
                f"Ep {episode+1:4d}/{episodes} "
                f"Reward={episode_reward:8.2f} "
                f"Cost={episode_cost:14.0f} "
                f"Stockout={avg_stockout:.4f} "
                f"Time={elapsed:5.1f}s"
            )

    train_time = time.time() - train_start

    logger.set_train_time(train_time)
    logger.save()

    return logger


def run_all_experiments(
    episodes=200,
    start_steps=500,
    device="cpu",
):
    results = {}

    for env_key, (env_label, env_fn) in ENV_REGISTRY.items():
        print(f"\n{'='*60}")
        print(f"Training: {env_label}")
        print(f"{'='*60}")

        env_config = {
            "products": PRODUCTS,
            "episode_length": EPISODE_LENGTH,
            "episodes": episodes,
        }

        logger = train_environment(
            env_name=env_key,
            env_fn=env_fn,
            env_config=env_config,
            episodes=episodes,
            start_steps=start_steps,
            device=device,
        )

        final_ep_cost = np.mean(
            logger.episode_costs[-20:]
        ) if len(logger.episode_costs) >= 20 else np.mean(
            logger.episode_costs
        )
        final_stockout = np.mean(
            logger.episode_stockout_ratios[-20:]
        ) if len(logger.episode_stockout_ratios) >= 20 else np.mean(
            logger.episode_stockout_ratios
        )
        best_cost = min(logger.episode_costs)

        results[env_key] = {
            "label": env_label,
            "final_avg_cost_per_ep": final_ep_cost,
            "best_cost_per_ep": best_cost,
            "final_avg_stockout_ratio": final_stockout,
            "total_train_time": logger.train_time,
            "reward_curve": logger.episode_rewards,
            "cost_curve": logger.episode_costs,
            "stockout_curve":
                logger.episode_stockout_ratios,
        }

        print(f"\n  Results for {env_label}:")
        print(f"    Avg Cost (last 20 ep): "
              f"{final_ep_cost:14.0f} VND")
        print(f"    Best Cost:             "
              f"{best_cost:14.0f} VND")
        print(f"    Avg Stockout (last 20): "
              f"{final_stockout:.4f}")
        print(f"    Training Time: {logger.train_time:.1f}s")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, default=200
    )
    parser.add_argument(
        "--start_steps", type=int, default=500
    )
    parser.add_argument(
        "--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--env", type=str, default=None,
        choices=list(ENV_REGISTRY.keys()) + [None],
        help="Run a single environment, or all if None"
    )
    args = parser.parse_args()

    if args.env is not None:
        env_fn = ENV_REGISTRY[args.env][1]
        env_config = {
            "products": PRODUCTS,
            "episode_length": EPISODE_LENGTH,
            "episodes": args.episodes,
        }
        logger = train_environment(
            env_name=args.env,
            env_fn=env_fn,
            env_config=env_config,
            episodes=args.episodes,
            start_steps=args.start_steps,
            device=args.device,
        )
        print(f"\nSaved logs to experiments/logs/{args.env}/")
        return

    results = run_all_experiments(
        episodes=args.episodes,
        start_steps=args.start_steps,
        device=args.device,
    )

    os.makedirs("experiments/results", exist_ok=True)

    summary = {}
    for key, r in results.items():
        summary[key] = {
            "label": r["label"],
            "final_avg_cost_per_ep":
                float(r["final_avg_cost_per_ep"]),
            "best_cost_per_ep":
                float(r["best_cost_per_ep"]),
            "final_avg_stockout_ratio":
                float(r["final_avg_stockout_ratio"]),
            "total_train_time":
                float(r["total_train_time"]),
        }

    with open(
        "experiments/results/summary.json", "w"
    ) as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY - All Experiments")
    print(f"{'='*60}")
    print(f"{'Environment':20s} {'Avg Cost':>16s} "
          f"{'Best Cost':>16s} {'Stockout':>10s} "
          f"{'Time':>8s}")
    print("-" * 72)
    for key, r in sorted(results.items()):
        print(
            f"{r['label']:20s} "
            f"{r['final_avg_cost_per_ep']:16.0f} "
            f"{r['best_cost_per_ep']:16.0f} "
            f"{r['final_avg_stockout_ratio']:10.4f} "
            f"{r['total_train_time']:8.1f}s"
        )
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
