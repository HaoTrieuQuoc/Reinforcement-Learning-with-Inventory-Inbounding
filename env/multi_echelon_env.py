import gym
import numpy as np
from gym import spaces
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator


WAREHOUSE_CAPACITY = np.array([
    500, 400, 200, 300, 800
], dtype=np.float32)

WAREHOUSE_INITIAL = np.array([
    150, 100, 50, 80, 200
], dtype=np.float32)

WH_STORAGE_COST = np.array([
    2000, 1500, 3000, 1000, 500
], dtype=np.float32)

RETAIL_STORAGE_COST = np.array([
    5000, 4000, 8000, 3000, 1000
], dtype=np.float32)

WH_TRANSPORT_COST = np.array([
    30000, 25000, 40000, 15000, 8000
], dtype=np.float32)

RETAIL_TRANSPORT_COST = np.array([
    20000, 15000, 30000, 10000, 5000
], dtype=np.float32)

WH_TO_RETAIL_LEAD_TIME = 2


class MultiEchelonEnv(gym.Env):

    def __init__(self, demand_generator=None):
        super().__init__()

        self.demand_generator = (
            demand_generator
            if demand_generator is not None
            else HolidayDemandGenerator()
        )

        num_prods = NUM_PRODUCTS
        state_dim = (
            num_prods * 12
            + 3
        )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(state_dim,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=np.concatenate([MIN_ORDER * 2, MIN_ORDER]),
            high=np.concatenate([MAX_ORDER * 3, MAX_ORDER]),
            dtype=np.float32
        )

        self.in_transit = np.zeros(
            (WH_TO_RETAIL_LEAD_TIME, num_prods),
            dtype=np.float32
        )

        self.reset()

    def _get_state(self):
        num_prods = NUM_PRODUCTS

        retail_inv_norm = self.retail_inventory / MAX_CAPACITY
        wh_inv_norm = self.warehouse_inventory / WAREHOUSE_CAPACITY
        demand_norm = self.current_demand / 100.0

        in_transit_norm = (
            np.sum(self.in_transit, axis=0) / MAX_CAPACITY
        )

        return np.concatenate([
            retail_inv_norm,
            wh_inv_norm,
            in_transit_norm,
            demand_norm,
            PURCHASE_COST / 50_000_000.0,
            RETAIL_STORAGE_COST / 10000.0,
            WH_STORAGE_COST / 5000.0,
            RETAIL_TRANSPORT_COST / 100000.0,
            WH_TRANSPORT_COST / 50000.0,
            SHORTAGE_PENALTY / 200000.0,
            PROCUREMENT_WEIGHT,
            MIN_INVENTORY / 100.0,
            [
                self.daily_budget_remaining / DAILY_BUDGET,
                self.transport_capacity_remaining / TRANSPORT_CAPACITY,
                self.day / EPISODE_LENGTH,
            ]
        ]).astype(np.float32)

    def reset(self):
        self.day = 0

        self.warehouse_inventory = WAREHOUSE_INITIAL.copy()
        self.retail_inventory = INITIAL_INVENTORY.copy()

        self.in_transit = np.zeros(
            (WH_TO_RETAIL_LEAD_TIME, NUM_PRODUCTS),
            dtype=np.float32
        )

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY

        self.current_demand = self.demand_generator.generate(0)
        self.done = False

        return self._get_state()

    def step(self, action):
        action = np.clip(
            action,
            self.action_space.low,
            self.action_space.high
        )
        action = np.round(action)

        order_to_wh = action[:NUM_PRODUCTS]
        transfer_to_retail = action[NUM_PRODUCTS:]

        wh_transport_cost = np.sum(order_to_wh * WH_TRANSPORT_COST)
        retail_transport_cost = np.sum(
            transfer_to_retail * RETAIL_TRANSPORT_COST
        )
        total_transport = wh_transport_cost + retail_transport_cost

        order_cost = np.sum(order_to_wh * PURCHASE_COST)
        total_spend = order_cost

        if total_spend > self.daily_budget_remaining:
            scale = self.daily_budget_remaining / max(total_spend, 1)
            order_to_wh = np.floor(order_to_wh * scale)
            order_cost = np.sum(order_to_wh * PURCHASE_COST)

        per_product_costs = order_to_wh * PURCHASE_COST
        exceeded = per_product_costs > PER_PRODUCT_BUDGET
        if np.any(exceeded):
            scale_factors = np.where(
                exceeded,
                PER_PRODUCT_BUDGET / np.maximum(per_product_costs, 1),
                1.0
            )
            order_to_wh = np.floor(order_to_wh * np.min(scale_factors))

        total_units_ordered = np.sum(order_to_wh)
        total_units_transferred = np.sum(transfer_to_retail)

        if total_units_ordered > self.transport_capacity_remaining:
            scale = (
                self.transport_capacity_remaining
                / max(total_units_ordered, 1)
            )
            order_to_wh = np.floor(order_to_wh * scale)

        if total_units_transferred > TRANSPORT_CAPACITY:
            scale = TRANSPORT_CAPACITY / max(total_units_transferred, 1)
            transfer_to_retail = np.floor(transfer_to_retail * scale)

        order_cost = np.sum(order_to_wh * PURCHASE_COST)
        wh_transport_cost = np.sum(order_to_wh * WH_TRANSPORT_COST)
        retail_transport_cost = np.sum(
            transfer_to_retail * RETAIL_TRANSPORT_COST
        )

        self.daily_budget_remaining -= order_cost
        self.transport_capacity_remaining -= np.sum(order_to_wh)

        self.warehouse_inventory += order_to_wh
        self.warehouse_inventory = np.minimum(
            self.warehouse_inventory, WAREHOUSE_CAPACITY
        )

        delivery_to_retail = self.in_transit[-1].copy()
        self.in_transit[1:] = self.in_transit[:-1]
        self.in_transit[0] = transfer_to_retail.copy()

        self.retail_inventory += delivery_to_retail
        self.retail_inventory = np.minimum(
            self.retail_inventory, MAX_CAPACITY
        )

        transfer_from_wh = np.minimum(
            transfer_to_retail, self.warehouse_inventory
        )
        self.warehouse_inventory -= transfer_from_wh

        demand = self.current_demand
        sales = np.minimum(self.retail_inventory, demand)
        self.retail_inventory -= sales
        shortage = np.maximum(demand - sales, 0)

        wh_storage = np.sum(
            self.warehouse_inventory * WH_STORAGE_COST
        )
        retail_storage = np.sum(
            self.retail_inventory * RETAIL_STORAGE_COST
        )
        total_storage = wh_storage + retail_storage

        shortage_penalty = np.sum(
            shortage * SHORTAGE_PENALTY
        )

        total_cost_value = (
            order_cost
            + total_storage
            + wh_transport_cost
            + retail_transport_cost
            + shortage_penalty
        )

        reward = -total_cost_value * REWARD_SCALE

        self.day += 1
        self.done = self.day >= EPISODE_LENGTH

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY

        self.current_demand = self.demand_generator.generate(self.day)

        next_state = self._get_state()

        stockout_count = np.sum(
            self.retail_inventory < MIN_INVENTORY
        )

        info = {
            "procurement_cost": order_cost,
            "wh_storage_cost": wh_storage,
            "retail_storage_cost": retail_storage,
            "storage_cost": total_storage,
            "wh_transport_cost": wh_transport_cost,
            "retail_transport_cost": retail_transport_cost,
            "transport_cost": wh_transport_cost + retail_transport_cost,
            "shortage_cost": shortage_penalty,
            "total_cost": total_cost_value,
            "stockout": stockout_count,
            "stockout_ratio": stockout_count / NUM_PRODUCTS,
            "shortage_units": np.sum(shortage),
            "wh_inventory_level": np.mean(self.warehouse_inventory),
            "retail_inventory_level": np.mean(self.retail_inventory),
        }

        return next_state, reward, self.done, info
