# train.py

import os

import torch
import numpy as np

from config import *
from env.inventory_env import InventoryEnv
from agent.replay_buffer import ReplayBuffer
from agent.sac_alphalr import SACAlphaLR
from utils.logger import TrainingLogger

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

env = InventoryEnv()

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

agent = SACAlphaLR(
    state_dim,
    action_dim,
    MAX_ORDER,
    device
)

buffer = ReplayBuffer(
    state_dim,
    action_dim
)

logger = TrainingLogger()

EPISODES = 500
BATCH_SIZE = 256
START_STEPS = 1000

total_steps = 0

for episode in range(EPISODES):

    state = env.reset()

    episode_reward = 0
    episode_cost = 0
    episode_stockout = 0
    steps_in_episode = 0

    done = False

    while not done:

        if total_steps < START_STEPS:

            action = np.clip(
                env.action_space.sample(),
                MIN_ORDER,
                MAX_ORDER
            )

        else:

            action = \
                agent.select_action(
                    state
                )

        next_state,\
        reward,\
        done,\
        info = env.step(action)

        buffer.add(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        episode_reward += reward
        episode_cost += info["total_cost"]
        episode_stockout += info["stockout_ratio"]

        total_steps += 1
        steps_in_episode += 1

        if len(buffer) > BATCH_SIZE:

            metrics = agent.train(
                buffer,
                BATCH_SIZE
            )

            logger.log_training(
                metrics["critic_loss"],
                metrics["actor_loss"],
                metrics["alpha_loss"],
                metrics["alpha"]
            )

    avg_stockout = (
        episode_stockout / steps_in_episode
    )

    logger.log_episode(
        episode_reward,
        episode_cost,
        avg_stockout
    )

    print(
        f"Ep {episode+1:4d}"
        f" Reward={episode_reward:8.4f}"
        f" Cost={episode_cost:14.0f}"
        f" Stockout={avg_stockout:.4f}"
    )

os.makedirs(
    "models/checkpoints",
    exist_ok=True
)

torch.save(
    agent.actor.state_dict(),
    "models/checkpoints/actor.pth"
)

torch.save(
    agent.critic.state_dict(),
    "models/checkpoints/critic.pth"
)

logger.save("logs")

logger.plot_reward("logs")

logger.plot_costs("logs")

logger.plot_stockout("logs")

logger.plot_losses("logs")

logger.plot_alpha("logs")

print("Training Complete")
