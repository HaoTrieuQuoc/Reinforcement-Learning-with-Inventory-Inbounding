import gym
import numpy as np
from gym import spaces
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator


SHELF_LIFE = np.array([
    180, 240, 365, 365, 365
], dtype=np.int32)

EXPIRATION_PENALTY = np.array([
    15000, 10000, 25000, 5000, 3000
], dtype=np.float32)


class PerishableInventoryEnv(gym.Env):

    def __init__(self, demand_generator=None):
        super().__init__()

        self.demand_generator = (
            demand_generator
            if demand_generator is not None
            else HolidayDemandGenerator()
        )

        state_dim = NUM_PRODUCTS * 8 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(state_dim,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=MIN_ORDER, high=MAX_ORDER,
            dtype=np.float32
        )

        self.inventory_age = np.zeros(
            (NUM_PRODUCTS, int(np.max(SHELF_LIFE))),
            dtype=np.float32
        )

        self.reset()

    def _get_state(self):
        total_inv = np.sum(self.inventory_age, axis=1)
        near_expiry = np.sum(
            self.inventory_age[:, -30:],
            axis=1
        )

        return np.concatenate([
            total_inv / 300.0,
            near_expiry / 100.0,
            self.current_demand / 100.0,
            PURCHASE_COST / 50_000_000.0,
            STORAGE_COST / 10000.0,
            SHORTAGE_PENALTY / 200000.0,
            PROCUREMENT_WEIGHT,
            SHELF_LIFE / 365.0,
            [
                self.daily_budget_remaining / DAILY_BUDGET,
                self.transport_capacity_remaining / TRANSPORT_CAPACITY,
                self.day / EPISODE_LENGTH,
            ]
        ]).astype(np.float32)

    def reset(self):
        self.day = 0
        self.inventory_age = np.zeros(
            (NUM_PRODUCTS, int(np.max(SHELF_LIFE))),
            dtype=np.float32
        )

        for p in range(NUM_PRODUCTS):
            init_qty = int(INITIAL_INVENTORY[p])
            random_ages = np.random.randint(
                0, max(1, SHELF_LIFE[p] // 2),
                size=init_qty
            )
            for age in random_ages:
                if age < SHELF_LIFE[p]:
                    self.inventory_age[p, age] += 1.0

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY
        self.current_demand = self.demand_generator.generate(0)

        return self._get_state()

    def step(self, action):
        action = np.clip(action, MIN_ORDER, MAX_ORDER)
        action = np.round(action)

        order_cost = np.sum(action * PURCHASE_COST)
        if order_cost > self.daily_budget_remaining:
            scale = self.daily_budget_remaining / max(order_cost, 1)
            action = np.floor(action * scale)
            order_cost = np.sum(action * PURCHASE_COST)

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

        order_cost = np.sum(action * PURCHASE_COST)
        self.daily_budget_remaining -= order_cost
        self.transport_capacity_remaining -= np.sum(action)

        self.inventory_age = np.roll(self.inventory_age, 1, axis=1)
        self.inventory_age[:, 0] = 0.0

        for p in range(NUM_PRODUCTS):
            if action[p] > 0:
                self.inventory_age[p, 0] += float(action[p])

        expired = np.zeros(NUM_PRODUCTS, dtype=np.float32)
        for p in range(NUM_PRODUCTS):
            shelf = SHELF_LIFE[p]
            if shelf < self.inventory_age.shape[1]:
                expired[p] = np.sum(self.inventory_age[p, shelf:])
                self.inventory_age[p, shelf:] = 0.0

        total_inventory = np.sum(self.inventory_age, axis=1)

        capacity_excess = np.maximum(
            total_inventory - MAX_CAPACITY, 0
        )
        total_inventory = np.minimum(total_inventory, MAX_CAPACITY)
        for p in range(NUM_PRODUCTS):
            if capacity_excess[p] > 0:
                inv_copy = self.inventory_age[p].copy()
                remaining = MAX_CAPACITY[p]
                for a in range(self.inventory_age.shape[1]):
                    remove = min(inv_copy[a], max(0, remaining))
                    if remove > 0:
                        self.inventory_age[p, a] = inv_copy[a] - remove
                        remaining -= remove
                        if remaining <= 0:
                            break
                if remaining < 0:
                    self.inventory_age[p, 0] += remaining

        demand = self.current_demand
        sales = np.minimum(total_inventory, demand)
        shortage = np.maximum(demand - sales, 0)

        for p in range(NUM_PRODUCTS):
            to_sell = int(sales[p])
            for a in range(self.inventory_age.shape[1]):
                if to_sell <= 0:
                    break
                sell_now = int(min(
                    self.inventory_age[p, a],
                    to_sell
                ))
                self.inventory_age[p, a] -= sell_now
                to_sell -= sell_now

        total_inventory = np.sum(self.inventory_age, axis=1)

        inventory_value = np.sum(total_inventory * STORAGE_COST)
        expiration_cost_val = np.sum(expired * EXPIRATION_PENALTY)

        transport_cost_val = np.sum(action * TRANSPORT_COST)
        shortage_penalty = np.sum(shortage * SHORTAGE_PENALTY)

        total_cost_value = (
            order_cost
            + inventory_value
            + transport_cost_val
            + shortage_penalty
            + expiration_cost_val
        )

        reward = -total_cost_value * REWARD_SCALE

        self.day += 1
        done = self.day >= EPISODE_LENGTH

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY
        self.current_demand = self.demand_generator.generate(self.day)

        next_state = self._get_state()

        stockout_count = np.sum(total_inventory < MIN_INVENTORY)
        expired_count = np.sum(expired)

        info = {
            "procurement_cost": order_cost,
            "storage_cost": inventory_value,
            "transport_cost": transport_cost_val,
            "shortage_cost": shortage_penalty,
            "expiration_cost": expiration_cost_val,
            "total_cost": total_cost_value,
            "stockout": stockout_count,
            "stockout_ratio": stockout_count / NUM_PRODUCTS,
            "expired_units": int(expired_count),
            "shortage_units": int(np.sum(shortage)),
        }

        return next_state, reward, done, info
