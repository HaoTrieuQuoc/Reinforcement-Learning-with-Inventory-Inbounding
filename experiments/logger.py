import os
import json

import numpy as np


class ExperimentLogger:

    def __init__(self, env_name, config=None):
        self.env_name = env_name
        self.config = config or {}
        self.train_time = 0

        self.episode_rewards = []
        self.episode_costs = []
        self.episode_stockout_ratios = []

        self.step_critic_losses = []
        self.step_actor_losses = []
        self.step_alpha_losses = []
        self.step_alphas = []

    def log_episode(self, reward, total_cost, stockout_ratio):
        self.episode_rewards.append(reward)
        self.episode_costs.append(total_cost)
        self.episode_stockout_ratios.append(stockout_ratio)

    def log_training(
        self, critic_loss, actor_loss, alpha_loss, alpha
    ):
        self.step_critic_losses.append(critic_loss)
        self.step_actor_losses.append(actor_loss)
        self.step_alpha_losses.append(alpha_loss)
        self.step_alphas.append(alpha)

    def set_train_time(self, train_time):
        self.train_time = train_time

    def save(self, output_dir=None):
        if output_dir is None:
            output_dir = f"experiments/logs/{self.env_name}"

        os.makedirs(output_dir, exist_ok=True)

        meta = {
            "env_name": self.env_name,
            "config": self.config,
            "train_time": self.train_time,
            "num_episodes": len(self.episode_rewards),
        }
        with open(
            f"{output_dir}/meta.json", "w"
        ) as f:
            json.dump(meta, f, indent=2)

        np.save(
            f"{output_dir}/episode_rewards.npy",
            np.array(self.episode_rewards),
        )
        np.save(
            f"{output_dir}/episode_costs.npy",
            np.array(self.episode_costs),
        )
        np.save(
            f"{output_dir}/episode_stockout.npy",
            np.array(self.episode_stockout_ratios),
        )
        np.save(
            f"{output_dir}/critic_losses.npy",
            np.array(self.step_critic_losses),
        )
        np.save(
            f"{output_dir}/actor_losses.npy",
            np.array(self.step_actor_losses),
        )
        np.save(
            f"{output_dir}/alpha_losses.npy",
            np.array(self.step_alpha_losses),
        )
        np.save(
            f"{output_dir}/alphas.npy",
            np.array(self.step_alphas),
        )

        return output_dir
