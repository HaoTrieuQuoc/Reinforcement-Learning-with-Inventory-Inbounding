# env/inventory_env.py

import gym
import numpy as np

from gym import spaces

from config import *
from env.demand_generator import DemandGenerator
from utils.cost_functions import total_cost


class InventoryEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.demand_generator = DemandGenerator()

        self.action_space = spaces.Box(
            low=MIN_ORDER,
            high=MAX_ORDER,
            dtype=np.float32
        )

        state_dim = NUM_PRODUCTS * 7 + 2

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )

        self.reset()

    def _get_state(self):

        normalized_demand = (
            self.current_demand / 100.0
        )

        return np.concatenate([
            self.inventory / 300.0,
            normalized_demand,
            PURCHASE_COST / 50_000_000.0,
            STORAGE_COST / 10000.0,
            TRANSPORT_COST / 100000.0,
            SHORTAGE_PENALTY / 200000.0,
            PROCUREMENT_WEIGHT,
            [
                self.daily_budget_remaining
                / DAILY_BUDGET,
                self.transport_capacity_remaining
                / TRANSPORT_CAPACITY
            ]
        ]).astype(np.float32)

    def reset(self):

        self.day = 0

        self.inventory = INITIAL_INVENTORY.copy()

        self.current_demand = \
            self.demand_generator.generate()

        self.daily_budget_remaining = DAILY_BUDGET

        self.transport_capacity_remaining = \
            TRANSPORT_CAPACITY

        return self._get_state()

    def step(self, action):

        action = np.clip(
            action,
            MIN_ORDER,
            MAX_ORDER
        )

        action = np.round(action)

        order_cost = np.sum(
            action * PURCHASE_COST
        )

        if order_cost > self.daily_budget_remaining:

            scale = \
                self.daily_budget_remaining \
                / order_cost

            action = action * scale

            action = np.floor(action)

            order_cost = np.sum(
                action * PURCHASE_COST
            )

        per_product_costs = (
            action * PURCHASE_COST
        )

        exceeded = per_product_costs > PER_PRODUCT_BUDGET

        if np.any(exceeded):

            scale_factors = np.where(
                exceeded,
                PER_PRODUCT_BUDGET
                / np.maximum(
                    per_product_costs,
                    1
                ),
                1.0
            )

            min_scale = np.min(scale_factors)

            action = np.floor(
                action * min_scale
            )

        total_units = np.sum(action)

        if total_units > self.transport_capacity_remaining:

            scale = (
                self.transport_capacity_remaining
                / total_units
            )

            action = np.floor(
                action * scale
            )

        order_cost = np.sum(
            action * PURCHASE_COST
        )

        self.daily_budget_remaining -= order_cost

        self.transport_capacity_remaining -= \
            np.sum(action)

        self.inventory += action

        self.inventory = np.minimum(
            self.inventory,
            MAX_CAPACITY
        )

        demand = self.current_demand

        sales = np.minimum(
            self.inventory,
            demand
        )

        self.inventory -= sales

        cost_dict = total_cost(
            inventory=self.inventory,
            order_qty=action,
            purchase_cost=PURCHASE_COST,
            procurement_weight=PROCUREMENT_WEIGHT,
            storage_cost_rate=STORAGE_COST,
            transport_cost_rate=TRANSPORT_COST,
            min_inventory=MIN_INVENTORY,
            penalty_rate=SHORTAGE_PENALTY
        )

        total_cost_value = cost_dict["total"]

        reward = -total_cost_value * REWARD_SCALE

        self.day += 1

        done = (
            self.day >= EPISODE_LENGTH
        )

        self.daily_budget_remaining = DAILY_BUDGET

        self.transport_capacity_remaining = \
            TRANSPORT_CAPACITY

        self.current_demand = \
            self.demand_generator.generate()

        next_state = self._get_state()

        info = {
            "procurement_cost":
                cost_dict["procurement"],
            "storage_cost":
                cost_dict["storage"],
            "transport_cost":
                cost_dict["transport"],
            "shortage_cost":
                cost_dict["shortage"],
            "total_cost":
                total_cost_value,
            "stockout":
                np.sum(
                    self.inventory
                    < MIN_INVENTORY
                ),
            "stockout_ratio":
                np.sum(
                    self.inventory
                    < MIN_INVENTORY
                ) / NUM_PRODUCTS
        }

        return (
            next_state,
            reward,
            done,
            info
        )
