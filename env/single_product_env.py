"""One product's warehouse+retail loop, decoupled from the other 4.

Built after 7 straight retrains of the joint 10-action MultiEchelonEnv
(env/multi_echelon_env.py) all failed the same symptom ("agent only ever
removes stock, never restocks") for at least 3-4 of the 5 products. Across
those 7 runs, WHICH product's order dimension "won" the shared SAC critic's
attention shifted with no consistent pattern (AirPods, then MacBook, never
price-correlated as first hypothesized) — evidence that the bottleneck was
never the reward formula, but competition between 10 jointly-learned action
dimensions inside one SAC actor/critic pair, where nothing stops one
dimension's gradient from dominating another's.

Splitting into 5 independent single-product agents (one SingleProductEnv +
one 2-action SAC agent per product, see pipeline.py's train_single_product)
removes that competition entirely: each agent's actor/critic only ever has
to represent ONE product's dynamics. The cost is that this env can no
longer arbitrate the SHARED constraints the joint env enforced (aggregate
DAILY_BUDGET, aggregate TRANSPORT_CAPACITY pools contended for by all 5
products) — those are approximated below as this product's fixed,
pre-allocated slice (config.PER_PRODUCT_BUDGET, TRANSPORT_CAPACITY /
NUM_PRODUCTS) instead of a pool dynamically contended for jointly. Does
not modify env/multi_echelon_env.py, config.py, or pipeline.py's existing
train()/evaluate() — the joint env and its outputs/actor.pth checkpoint
are left fully intact for backward compatibility.
"""

import gym
import numpy as np
from gym import spaces

from config import *
from env.advanced_demand_generator import HolidayDemandGenerator
from env.multi_echelon_env import (
    WAREHOUSE_INITIAL,
    WH_STORAGE_COST,
    RETAIL_STORAGE_COST,
    WH_TRANSPORT_COST,
    RETAIL_TRANSPORT_COST,
    WH_TO_RETAIL_LEAD_TIME,
)

PRODUCT_TRANSPORT_CAP = TRANSPORT_CAPACITY / NUM_PRODUCTS
CARTON_CAP_EPS = 1e-4


class ProductDemandView:
    """Exposes one product's scalar demand from a shared NUM_PRODUCTS-dim
    generator. Used only for independent per-product TRAINING, where
    correlation across products doesn't matter — the dashboard's combined
    365-day rollout (dashboard/backend/rollout.py) instead injects a single
    shared draw into all 5 envs via SingleProductEnv.step()'s
    external_demand argument, so it doesn't use this wrapper.
    """

    def __init__(self, base_generator, product_idx):
        self.base_generator = base_generator
        self.product_idx = product_idx

    def generate(self, day, day_of_week=None):
        return self.base_generator.generate(day, day_of_week)[self.product_idx]


class SingleProductEnv(gym.Env):

    def __init__(self, product_idx, demand_generator=None):
        super().__init__()
        self.product_idx = product_idx

        self.demand_generator = (
            demand_generator
            if demand_generator is not None
            else ProductDemandView(HolidayDemandGenerator(), product_idx)
        )

        # State: retail level, warehouse level (vs. this product's own
        # target buffer), carton utilization, in-transit, today's demand,
        # 7-day demand trend, budget/transport headroom, day fraction.
        # Static per-product constants (PURCHASE_COST, MIN_INVENTORY, ...)
        # are deliberately left out of the joint env's state design here:
        # a dedicated single-product agent never needs to distinguish
        # "which product am I" from a feature, since it's always the same
        # one — including those would just be wasted, constant input dims.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array(
                [MIN_ORDER[product_idx] * 2, MIN_ORDER[product_idx]], dtype=np.float32
            ),
            high=np.array(
                [MAX_ORDER[product_idx] * 3, MAX_ORDER[product_idx]], dtype=np.float32
            ),
            dtype=np.float32,
        )

        self.target_buffer = (
            MIN_INVENTORY[product_idx]
            + BUFFER_MULTIPLIER[product_idx]
            * AVG_DAILY_DEMAND[product_idx]
            * REPLENISHMENT_CYCLE_DAYS
        )

        self.reset()

    def _get_state(self):
        i = self.product_idx
        retail_inv_norm = self.retail_inventory / MAX_CAPACITY[i]
        wh_level_norm = self.warehouse_inventory / max(self.target_buffer, 1)
        wh_cartons_occupied = self.warehouse_inventory / UNITS_PER_CARTON[i]
        wh_cartons_norm = wh_cartons_occupied / PER_PRODUCT_CARTON_CAP[i]
        in_transit_norm = np.sum(self.in_transit) / MAX_CAPACITY[i]
        demand_norm = self.current_demand / 100.0
        demand_trend_norm = np.mean(self.demand_history) / 100.0
        budget_norm = self.budget_remaining / PER_PRODUCT_BUDGET[i]
        day_frac = self.day / EPISODE_LENGTH

        return np.array([
            retail_inv_norm,
            wh_level_norm,
            wh_cartons_norm,
            in_transit_norm,
            demand_norm,
            demand_trend_norm,
            budget_norm,
            self.transport_remaining / PRODUCT_TRANSPORT_CAP,
            day_frac,
        ], dtype=np.float32)

    def reset(self):
        i = self.product_idx
        self.day = 0
        self.warehouse_inventory = float(WAREHOUSE_INITIAL[i])
        self.retail_inventory = float(INITIAL_INVENTORY[i])
        self.in_transit = np.zeros(WH_TO_RETAIL_LEAD_TIME, dtype=np.float32)
        self.budget_remaining = float(PER_PRODUCT_BUDGET[i])
        self.transport_remaining = float(PRODUCT_TRANSPORT_CAP)

        self.current_demand = float(self.demand_generator.generate(0))
        self.demand_history = np.full(7, self.current_demand, dtype=np.float32)
        self.done = False

        return self._get_state()

    def step(self, action, external_demand=None):
        i = self.product_idx
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # order_to_wh uses this product's own round-up threshold (see
        # config.ORDER_ROUND_THRESHOLD) instead of plain np.round(), since a fixed
        # 0.5 threshold created a zero-gradient dead zone for MacBook (raw actions
        # below 0.5 all round to 0 and get identical reward, so the critic never
        # learns to push past it). transfer_to_retail keeps standard rounding —
        # only the order dimension showed this failure mode.
        order_to_wh = np.floor(action[0] + (1.0 - ORDER_ROUND_THRESHOLD[i]))
        transfer_to_retail = np.round(action[1])
        order_to_wh, transfer_to_retail = float(order_to_wh), float(transfer_to_retail)

        order_cost = order_to_wh * PURCHASE_COST[i]
        if order_cost > self.budget_remaining:
            scale = self.budget_remaining / max(order_cost, 1)
            order_to_wh = np.floor(order_to_wh * scale)

        order_to_wh = min(order_to_wh, np.floor(PRODUCT_TRANSPORT_CAP))
        transfer_to_retail = min(transfer_to_retail, np.floor(PRODUCT_TRANSPORT_CAP))

        retail_headroom = max(
            MAX_CAPACITY[i] - self.retail_inventory - np.sum(self.in_transit), 0
        )
        transfer_to_retail = min(transfer_to_retail, np.floor(retail_headroom))

        current_cartons = self.warehouse_inventory / UNITS_PER_CARTON[i]
        projected_cartons = current_cartons + order_to_wh / UNITS_PER_CARTON[i]
        if projected_cartons > PER_PRODUCT_CARTON_CAP[i] + CARTON_CAP_EPS:
            available_cartons = max(PER_PRODUCT_CARTON_CAP[i] - current_cartons, 0)
            order_cartons = order_to_wh / UNITS_PER_CARTON[i]
            if order_cartons > 0:
                scale = min(available_cartons / max(order_cartons, 1e-6), 1.0)
                order_to_wh = np.floor(order_to_wh * scale)

        order_cost = order_to_wh * PURCHASE_COST[i]
        wh_transport_cost = order_to_wh * WH_TRANSPORT_COST[i]
        retail_transport_cost = transfer_to_retail * RETAIL_TRANSPORT_COST[i]

        self.budget_remaining -= order_cost
        self.transport_remaining -= order_to_wh

        pre_order_inventory = self.warehouse_inventory
        self.warehouse_inventory += order_to_wh

        # transfer_from_wh must be computed and applied to warehouse_inventory
        # BEFORE it's queued into in_transit, and only the clamped amount may
        # be queued. Queuing the raw transfer_to_retail here let an agent
        # request a transfer bigger than what the warehouse actually held —
        # the full amount would still arrive at retail after the lead time,
        # conjuring inventory that was never ordered or paid for. This is
        # what let MacBook's policy sit at warehouse=0 all year while retail
        # kept refilling itself for free, with no real reorder signal ever
        # needed.
        transfer_from_wh = min(transfer_to_retail, self.warehouse_inventory)
        self.warehouse_inventory -= transfer_from_wh

        delivery_to_retail = float(self.in_transit[-1])
        self.in_transit[1:] = self.in_transit[:-1]
        self.in_transit[0] = transfer_from_wh

        self.retail_inventory += delivery_to_retail
        self.retail_inventory = min(self.retail_inventory, MAX_CAPACITY[i])

        demand = (
            float(external_demand)
            if external_demand is not None
            else self.current_demand
        )
        sales = min(self.retail_inventory, demand)
        self.retail_inventory -= sales
        shortage = max(demand - sales, 0)

        self.demand_history = np.roll(self.demand_history, -1)
        self.demand_history[-1] = demand

        wh_storage = self.warehouse_inventory * WH_STORAGE_COST[i]
        retail_storage = self.retail_inventory * RETAIL_STORAGE_COST[i]
        shortage_penalty = shortage * SHORTAGE_PENALTY[i]

        # Credits the unit's full selling price (cost + margin) back when it's
        # actually sold. Without this, order_cost debited 1.0x normalized
        # reward per unit with no offsetting credit, while shortage_penalty
        # only cost 0.1x — making "never order, eat the shortage" the reward-
        # optimal policy regardless of training duration (see MARGIN_MULTIPLIER
        # in config.py for the full incident writeup).
        sales_revenue = sales * PURCHASE_COST[i] * MARGIN_MULTIPLIER[i]

        overstock_units = max(self.warehouse_inventory - self.target_buffer, 0)
        overstock_penalty = overstock_units * OVERSTOCK_WEIGHT[i]

        # Measured against RETAIL, not warehouse: the real business risk is
        # running out at the store, not an empty warehouse. Penalizing an
        # empty warehouse on its own punished MacBook for a genuinely good
        # policy — its demand is so low (1/day) that dumping the initial
        # warehouse stock into retail once covers the whole 365-day episode
        # (retail stayed at 76-80/80 the whole year, zero real stockouts),
        # yet the old warehouse-based formula still fired understock_penalty
        # on 362/365 days (~2B VND/year) because the warehouse itself sat
        # empty. That penalty had no reachable fix via ordering more or
        # training longer, since the "problem" it was flagging wasn't real.
        understock_units = max(MIN_INVENTORY[i] - self.retail_inventory, 0)
        understock_penalty = understock_units * UNDERSTOCK_WEIGHT[i]

        pre_order_deficit = max(MIN_INVENTORY[i] - pre_order_inventory, 0)
        restock_credit = min(order_to_wh, pre_order_deficit)
        restock_bonus = restock_credit * UNDERSTOCK_WEIGHT[i] * REPLENISHMENT_CYCLE_DAYS

        fill_utilization = self.warehouse_inventory / max(self.target_buffer, 1)
        fill_efficiency_score = max(
            0.0, 1.0 - abs(fill_utilization - 0.925) / 0.925
        )
        fill_efficiency_bonus = (
            fill_efficiency_score * (0.15 * self.target_buffer) * FILL_EFFICIENCY_WEIGHT[i]
        )

        total_cost = (
            order_cost
            + wh_storage
            + retail_storage
            + wh_transport_cost
            + retail_transport_cost
            + shortage_penalty
            + overstock_penalty
            + understock_penalty
            - fill_efficiency_bonus
            - restock_bonus
            - sales_revenue
        )
        normalized_cost = total_cost / PURCHASE_COST[i]
        reward = -normalized_cost * REWARD_SCALE_NORM

        self.day += 1
        self.done = self.day >= EPISODE_LENGTH
        self.budget_remaining = float(PER_PRODUCT_BUDGET[i])
        self.transport_remaining = float(PRODUCT_TRANSPORT_CAP)

        self.current_demand = float(self.demand_generator.generate(self.day))

        next_state = self._get_state()

        info = {
            "procurement_cost": order_cost,
            "wh_storage_cost": wh_storage,
            "retail_storage_cost": retail_storage,
            "wh_transport_cost": wh_transport_cost,
            "retail_transport_cost": retail_transport_cost,
            "shortage_cost": shortage_penalty,
            "overstock_penalty": overstock_penalty,
            "overstock_units": overstock_units,
            "understock_penalty": understock_penalty,
            "understock_units": understock_units,
            "restock_bonus": restock_bonus,
            "fill_efficiency_bonus": fill_efficiency_bonus,
            "fill_efficiency_score": fill_efficiency_score,
            "sales_revenue": sales_revenue,
            "sales_units": sales,
            "total_cost": total_cost,
            "stockout": int(self.retail_inventory < MIN_INVENTORY[i]),
            "shortage_units": shortage,
            "warehouse_inventory": self.warehouse_inventory,
            "retail_inventory": self.retail_inventory,
            "wh_cartons_occupied": self.warehouse_inventory / UNITS_PER_CARTON[i],
        }

        return next_state, reward, self.done, info
