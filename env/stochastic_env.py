import gym
import numpy as np
from gym import spaces
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator


LEAD_TIME = 3

SUPPLY_RELIABILITY = 0.95

SUPPLY_STD = 0.05


class StochasticSupplyEnv(gym.Env):

    def __init__(self, demand_generator=None):
        super().__init__()

        self.demand_generator = (
            demand_generator
            if demand_generator is not None
            else HolidayDemandGenerator()
        )

        state_dim = NUM_PRODUCTS * 9 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(state_dim,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=MIN_ORDER, high=MAX_ORDER,
            dtype=np.float32
        )

        self.reset()

    def _get_state(self):
        pipeline_inv = np.sum(self.pipeline, axis=0)

        return np.concatenate([
            self.inventory / 300.0,
            pipeline_inv / 300.0,
            self.current_demand / 100.0,
            PURCHASE_COST / 50_000_000.0,
            STORAGE_COST / 10000.0,
            TRANSPORT_COST / 100000.0,
            SHORTAGE_PENALTY / 200000.0,
            PROCUREMENT_WEIGHT,
            np.full(NUM_PRODUCTS, SUPPLY_RELIABILITY),
            [
                self.daily_budget_remaining / DAILY_BUDGET,
                self.transport_capacity_remaining / TRANSPORT_CAPACITY,
                self.day / EPISODE_LENGTH,
            ]
        ]).astype(np.float32)

    def reset(self):
        self.day = 0
        self.inventory = INITIAL_INVENTORY.copy()

        self.pipeline = np.zeros(
            (LEAD_TIME, NUM_PRODUCTS),
            dtype=np.float32
        )

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY
        self.current_demand = self.demand_generator.generate(0)

        return self._get_state()

    def _apply_supply_uncertainty(self, order):
        noise = np.random.normal(0, SUPPLY_STD, size=NUM_PRODUCTS)
        reliability = np.clip(
            SUPPLY_RELIABILITY + noise,
            0.7, 1.0
        )
        return np.floor(order * reliability)

    def step(self, action):
        action = np.clip(action, MIN_ORDER, MAX_ORDER)
        action = np.round(action)

        order_cost = np.sum(action * PURCHASE_COST)
        if order_cost > self.daily_budget_remaining:
            scale = self.daily_budget_remaining / max(order_cost, 1)
            action = np.floor(action * scale)

        per_product_costs = action * PURCHASE_COST
        exceeded = per_product_costs > PER_PRODUCT_BUDGET
        if np.any(exceeded):
            scale_factors = np.where(
                exceeded,
                PER_PRODUCT_BUDGET / np.maximum(per_product_costs, 1),
                1.0
            )
            action = np.floor(action * np.min(scale_factors))

        total_units = np.sum(action)
        if total_units > self.transport_capacity_remaining:
            scale = self.transport_capacity_remaining / max(total_units, 1)
            action = np.floor(action * scale)

        actual_order = self._apply_supply_uncertainty(action)
        actual_order = np.maximum(actual_order, 0)

        order_cost = np.sum(actual_order * PURCHASE_COST)
        self.daily_budget_remaining -= np.sum(action * PURCHASE_COST)
        self.transport_capacity_remaining -= np.sum(action)

        received = self.pipeline[-1].copy()
        self.pipeline[1:] = self.pipeline[:-1]
        self.pipeline[0] = actual_order.copy()

        self.inventory += received
        self.inventory = np.minimum(self.inventory, MAX_CAPACITY)

        demand = self.current_demand
        sales = np.minimum(self.inventory, demand)
        self.inventory -= sales
        shortage = np.maximum(demand - sales, 0)

        inv_value = np.sum(self.inventory * STORAGE_COST)
        transport_value = np.sum(actual_order * TRANSPORT_COST)
        shortage_penalty = np.sum(shortage * SHORTAGE_PENALTY)

        total_cost_value = (
            order_cost + inv_value + transport_value + shortage_penalty
        )

        reward = -total_cost_value * REWARD_SCALE

        self.day += 1
        done = self.day >= EPISODE_LENGTH

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY
        self.current_demand = self.demand_generator.generate(self.day)

        next_state = self._get_state()

        stockout_count = np.sum(self.inventory < MIN_INVENTORY)
        supply_shortfall = np.sum(action - actual_order)

        info = {
            "procurement_cost": order_cost,
            "storage_cost": inv_value,
            "transport_cost": transport_value,
            "shortage_cost": shortage_penalty,
            "total_cost": total_cost_value,
            "stockout": stockout_count,
            "stockout_ratio": stockout_count / NUM_PRODUCTS,
            "supply_shortfall": int(supply_shortfall),
            "intended_order": int(np.sum(action)),
            "actual_received": int(np.sum(actual_order)),
        }

        return next_state, reward, done, info
