# utils/logger.py

import os
import pandas as pd
import matplotlib.pyplot as plt


class TrainingLogger:

    def __init__(self):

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

    def log_training(self, critic_loss, actor_loss, alpha_loss, alpha):

        self.step_critic_losses.append(critic_loss)
        self.step_actor_losses.append(actor_loss)
        self.step_alpha_losses.append(alpha_loss)
        self.step_alphas.append(alpha)

    def save(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        df_ep = pd.DataFrame({
            "episode": range(
                1,
                len(self.episode_rewards) + 1
            ),
            "reward": self.episode_rewards,
            "total_cost": self.episode_costs,
            "stockout_ratio":
                self.episode_stockout_ratios
        })

        df_ep.to_csv(
            f"{output_dir}/episodes.csv",
            index=False
        )

        df_step = pd.DataFrame({
            "step": range(
                1,
                len(self.step_critic_losses) + 1
            ),
            "critic_loss":
                self.step_critic_losses,
            "actor_loss":
                self.step_actor_losses,
            "alpha_loss":
                self.step_alpha_losses,
            "alpha": self.step_alphas
        })

        df_step.to_csv(
            f"{output_dir}/training_steps.csv",
            index=False
        )

    def plot_reward(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        plt.plot(self.episode_rewards)

        plt.xlabel("Episode")
        plt.ylabel("Reward (negative cost)")
        plt.title("Episode Reward")
        plt.grid(True)

        plt.savefig(
            f"{output_dir}/reward_curve.png"
        )

        plt.close()

    def plot_costs(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        plt.plot(self.episode_costs)

        plt.xlabel("Episode")
        plt.ylabel("Total Cost (VND)")
        plt.title("Episode Total Cost")
        plt.grid(True)

        plt.savefig(
            f"{output_dir}/cost_curve.png"
        )

        plt.close()

    def plot_stockout(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        plt.plot(self.episode_stockout_ratios)

        plt.xlabel("Episode")
        plt.ylabel("Stockout Ratio")
        plt.title("Episode Stockout Ratio")
        plt.grid(True)

        plt.savefig(
            f"{output_dir}/stockout_curve.png"
        )

        plt.close()

    def plot_losses(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        plt.plot(
            self.step_critic_losses,
            label="Critic Loss",
            alpha=0.7
        )

        plt.plot(
            self.step_actor_losses,
            label="Actor Loss",
            alpha=0.7
        )

        plt.legend()
        plt.xlabel("Training Step")
        plt.ylabel("Loss")
        plt.title("Training Losses")
        plt.grid(True)

        plt.savefig(
            f"{output_dir}/loss_curve.png"
        )

        plt.close()

    def plot_alpha(self, output_dir="logs"):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        plt.plot(self.step_alphas)

        plt.xlabel("Training Step")
        plt.ylabel("Alpha")
        plt.title("Entropy Temperature")
        plt.grid(True)

        plt.savefig(
            f"{output_dir}/alpha_curve.png"
        )

        plt.close()
