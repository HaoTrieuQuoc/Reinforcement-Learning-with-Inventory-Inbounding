# evaluate.py

import torch
import numpy as np

from config import *
from env.inventory_env import InventoryEnv
from agent.sac_alphalr import SACAlphaLR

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

agent.actor.load_state_dict(
    torch.load(
        "models/checkpoints/actor.pth",
        map_location=device
    )
)

agent.actor.eval()

state = env.reset()

done = False

total_reward = 0
total_cost = 0
total_stockout = 0

steps = 0

while not done:

    action = agent.select_action(
        state
    )

    state,\
    reward,\
    done,\
    info = env.step(
        action
    )

    total_reward += reward
    total_cost += info["total_cost"]
    total_stockout += info["stockout_ratio"]

    steps += 1

    print(
        f"Day {steps:3d}"
        f" | Procurement: {info['procurement_cost']:14.0f}"
        f" | Storage: {info['storage_cost']:10.0f}"
        f" | Transport: {info['transport_cost']:10.0f}"
        f" | Shortage: {info['shortage_cost']:10.0f}"
        f" | Total: {info['total_cost']:14.0f}"
    )

print("=" * 70)

print(
    f"Total Reward: {total_reward:.4f}"
)

print(
    f"Total Cost:   {total_cost:14.0f} VND"
)

print(
    f"Avg Daily Cost: {total_cost / steps:10.0f} VND"
)

print(
    f"Avg Stockout Ratio: {total_stockout / steps:.4f}"
)
