import gym
import numpy as np
from gym import spaces
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator


WAREHOUSE_INITIAL = np.array([
    415, 243, 168, 251, 600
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
            num_prods * 13
            + 4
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
        wh_cartons_occupied = self.warehouse_inventory / UNITS_PER_CARTON
        wh_cartons_norm = wh_cartons_occupied / TOTAL_WAREHOUSE_CARTONS
        demand_norm = self.current_demand / 100.0

        # Rolling 7-day average demand per product, same normalization as
        # demand_norm above. A single day's demand alone is noisy (a slow
        # day looks identical to the start of a real depletion trend), so
        # the actor had no reliable signal to tell "warehouse draining
        # because of sustained demand" apart from "one noisy low-demand
        # day" — this gives it the smoothed trend directly instead of
        # requiring the policy network to infer it from raw per-step demand
        # alone. Maintained in reset()/step() via self.demand_history.
        demand_trend_norm = self.demand_history.mean(axis=0) / 100.0

        in_transit_norm = (
            np.sum(self.in_transit, axis=0) / MAX_CAPACITY
        )

        total_carton_utilization = (
            np.sum(wh_cartons_occupied) / TOTAL_WAREHOUSE_CARTONS
        )

        return np.concatenate([
            retail_inv_norm,
            wh_cartons_norm,
            in_transit_norm,
            demand_norm,
            demand_trend_norm,
            PURCHASE_COST / 50_000_000.0,
            RETAIL_STORAGE_COST / 10000.0,
            WH_STORAGE_COST / 5000.0,
            RETAIL_TRANSPORT_COST / 100000.0,
            WH_TRANSPORT_COST / 50000.0,
            SHORTAGE_PENALTY / 5_000_000.0,
            PROCUREMENT_WEIGHT,
            MIN_INVENTORY / 100.0,
            [
                self.daily_budget_remaining / DAILY_BUDGET,
                self.transport_capacity_remaining / TRANSPORT_CAPACITY,
                self.day / EPISODE_LENGTH,
                total_carton_utilization,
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

        # Rolling 7-day demand history for demand_trend_norm in _get_state().
        # Warm-started by repeating day-0 demand (rather than zeros) so the
        # trend feature doesn't read as "zero demand" for the first week of
        # every episode, which would bias the agent to under-order early on.
        self.demand_history = np.tile(self.current_demand, (7, 1)).astype(np.float32)

        state = self._get_state()
        if len(state) != self.observation_space.shape[0]:
            raise ValueError(
                f"_get_state() length {len(state)} != declared "
                f"observation_space shape {self.observation_space.shape[0]}"
            )
        return state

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

        # Cap transfer_to_retail at retail's remaining headroom (MAX_CAPACITY
        # minus what's already there or already in transit). Without this,
        # a transfer committed today debits warehouse_inventory immediately
        # (below) but only actually lands at retail WH_TO_RETAIL_LEAD_TIME
        # days later, where retail_inventory gets silently clamped to
        # MAX_CAPACITY — any excess just vanishes, destroying warehouse
        # stock for no benefit. A full-episode rollout after the
        # PER_PRODUCT_CARTON_CAP fix (above) showed exactly this: the
        # trained agent kept transferring ~12/day to an already-full retail
        # bucket while reordering only ~1/day, so the warehouse drained to 0
        # by day ~30 and stayed there — not because the agent chose not to
        # reorder, but because its legitimate small reorders couldn't keep
        # pace with stock being destroyed by oversized transfers. Every
        # other action in this method (order_to_wh against budget/transport/
        # carton caps) is pre-scaled before being committed; transfer_to_retail
        # was the one exception.
        retail_headroom = np.maximum(
            MAX_CAPACITY - self.retail_inventory - np.sum(self.in_transit, axis=0),
            0
        )
        transfer_to_retail = np.minimum(transfer_to_retail, np.floor(retail_headroom))

        # Capped per product (PER_PRODUCT_CARTON_CAP), not just in aggregate
        # against TOTAL_WAREHOUSE_CARTONS: an aggregate-only cap lets one
        # product hoard the entire shared budget, which then silently zeroes
        # every other product's order for the rest of the episode with no
        # way to recover (see config.py's PER_PRODUCT_CARTON_CAP comment for
        # the rollout that exposed this). Each product is scaled down
        # independently against its own carton share instead.
        # Epsilon guards against float32 rounding flagging an order that
        # exactly fills the remaining cap as "exceeded", which would then
        # floor() a whole unit off an otherwise-exact boundary order.
        CARTON_CAP_EPS = 1e-4
        current_cartons_per_product = self.warehouse_inventory / UNITS_PER_CARTON
        projected_cartons_per_product = (
            current_cartons_per_product + order_to_wh / UNITS_PER_CARTON
        )
        exceeded_cap = (
            projected_cartons_per_product > PER_PRODUCT_CARTON_CAP + CARTON_CAP_EPS
        )
        if np.any(exceeded_cap):
            available_cartons = np.maximum(
                PER_PRODUCT_CARTON_CAP - current_cartons_per_product, 0
            )
            order_cartons = order_to_wh / UNITS_PER_CARTON
            scale = np.where(
                exceeded_cap & (order_cartons > 0),
                available_cartons / np.maximum(order_cartons, 1e-6),
                1.0
            )
            order_to_wh = np.floor(order_to_wh * np.minimum(scale, 1.0))

        order_cost = np.sum(order_to_wh * PURCHASE_COST)
        wh_transport_cost = np.sum(order_to_wh * WH_TRANSPORT_COST)
        retail_transport_cost = np.sum(
            transfer_to_retail * RETAIL_TRANSPORT_COST
        )

        self.daily_budget_remaining -= order_cost
        self.transport_capacity_remaining -= np.sum(order_to_wh)

        pre_order_inventory = self.warehouse_inventory.copy()
        self.warehouse_inventory += order_to_wh

        # transfer_from_wh must be computed and applied to warehouse_inventory
        # BEFORE it's queued into in_transit, and only the clamped amount may
        # be queued. Queuing the raw transfer_to_retail here let an agent
        # request a transfer bigger than what the warehouse actually held —
        # the full amount would still arrive at retail after the lead time,
        # conjuring inventory that was never ordered or paid for.
        transfer_from_wh = np.minimum(
            transfer_to_retail, self.warehouse_inventory
        )
        self.warehouse_inventory -= transfer_from_wh

        delivery_to_retail = self.in_transit[-1].copy()
        self.in_transit[1:] = self.in_transit[:-1]
        self.in_transit[0] = transfer_from_wh.copy()

        self.retail_inventory += delivery_to_retail
        self.retail_inventory = np.minimum(
            self.retail_inventory, MAX_CAPACITY
        )

        demand = self.current_demand
        sales = np.minimum(self.retail_inventory, demand)
        self.retail_inventory -= sales
        shortage = np.maximum(demand - sales, 0)

        self.demand_history = np.roll(self.demand_history, -1, axis=0)
        self.demand_history[-1] = demand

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

        # Credits each unit's full selling price (cost + margin) back when
        # it's actually sold. Without this, order_cost debited 1.0x
        # normalized reward per unit with no offsetting credit, while
        # shortage_penalty only cost 0.1x — making "never order, eat the
        # shortage" the reward-optimal policy for every product regardless
        # of training duration (see MARGIN_MULTIPLIER in config.py).
        sales_revenue = np.sum(sales * PURCHASE_COST * MARGIN_MULTIPLIER)

        target_buffer = (
            MIN_INVENTORY
            + BUFFER_MULTIPLIER * AVG_DAILY_DEMAND * REPLENISHMENT_CYCLE_DAYS
        )
        overstock_units = np.maximum(
            self.warehouse_inventory - target_buffer, 0
        )
        overstock_penalty = np.sum(overstock_units * OVERSTOCK_WEIGHT)

        # Understock penalty: symmetric counterpart to overstock_penalty
        # above. Without this, the only cost tied to warehouse_inventory
        # being low is shortage_penalty (retail selling out) and the
        # fill_efficiency_bonus foregone (which tapers to exactly zero
        # once warehouse_inventory hits 0, giving almost no gradient near
        # empty). A full-episode rollout after the carton-cap and
        # retail-headroom fixes showed the trained agent exploiting that
        # gap directly: for the two most expensive products (iPhone,
        # iPad) it drained the warehouse to 0 in the first ~100 days via
        # one large transfer_to_retail burst, then never reordered again
        # for the rest of the 365-day episode, because retail's large
        # initial buffer meant no shortage_penalty ever fired within the
        # horizon — the warehouse being permanently empty was a free
        # action. Charging a direct, roughly-linear cost the moment
        # warehouse_inventory dips under MIN_INVENTORY (not just the
        # softer target_buffer band the fill bonus uses) gives a much
        # stronger gradient right at the empty end, where it was
        # previously weakest.
        understock_units = np.maximum(
            MIN_INVENTORY - self.warehouse_inventory, 0
        )
        understock_penalty = np.sum(understock_units * UNDERSTOCK_WEIGHT)

        # Restock bonus: immediate, same-day reward for the portion of
        # order_to_wh that closes a pre-existing deficit below MIN_INVENTORY.
        # Added because understock_penalty alone puts the payoff for
        # reordering too far in the future for SAC's TD learning to find:
        # one full iPhone order costs ~1.25B VND immediately (order_cost),
        # while avoiding understock_penalty only pays back ~10M VND/day —
        # about 125 days to break even, which sits outside the effective
        # horizon of a gamma=0.99 discount (~100 steps) and is exactly the
        # gap a stochastic-action-variance probe after the 5th retrain
        # confirmed: the actor had nonzero explore variance (so it WAS
        # trying different order sizes) but its mean stayed near zero,
        # meaning the critic never learned reordering pays off. Rather than
        # requiring the discounted future to carry that signal, this pays
        # out up front the equivalent of REPLENISHMENT_CYCLE_DAYS worth of
        # avoided understock_penalty the moment the deficit is filled,
        # collapsing a 125-day payback into a same-day one that's still
        # net-negative overall (bonus < order_cost, so hoarding-for-bonus
        # isn't profitable) but cheap enough to bring reordering inside
        # the discount horizon where the critic can actually learn it.
        pre_order_deficit = np.maximum(MIN_INVENTORY - pre_order_inventory, 0)
        restock_credit = np.minimum(order_to_wh, pre_order_deficit)
        restock_bonus = np.sum(
            restock_credit * UNDERSTOCK_WEIGHT * REPLENISHMENT_CYCLE_DAYS
        )

        # Fill-efficiency bonus: reward each product for sitting in the
        # 85%-100% band of its own target_buffer (i.e. "rack nearly full,
        # not over"), tapering to zero at 0% and at 115% utilization. Using
        # a triangular shape (not a step function) keeps the gradient
        # informative near the band edges instead of a flat plateau.
        # Scaled by 15% of target_buffer (the width of that band) rather
        # than the full buffer — using the full buffer as the multiplier
        # made the bonus ~5x larger than a typical overstock_penalty hit,
        # which would have let "stay in the fill band" dominate every
        # other cost term. 15% keeps the bonus in the same order of
        # magnitude as the overstock penalty it's meant to sit just under.
        # Modeled as a cost *reduction* so it composes with total_cost_value
        # the same way every other term here does.
        fill_utilization = self.warehouse_inventory / np.maximum(
            target_buffer, 1
        )
        fill_efficiency_score = np.maximum(
            0.0, 1.0 - np.abs(fill_utilization - 0.925) / 0.925
        )
        fill_efficiency_bonus = np.sum(
            fill_efficiency_score
            * (0.15 * target_buffer)
            * FILL_EFFICIENCY_WEIGHT
        )

        total_cost_value = (
            order_cost
            + total_storage
            + wh_transport_cost
            + retail_transport_cost
            + shortage_penalty
            + overstock_penalty
            + understock_penalty
            - fill_efficiency_bonus
            - restock_bonus
            - sales_revenue
        )

        # Per-product reward normalization: divide each product's cost
        # contribution by its own PURCHASE_COST before summing into the
        # reward (total_cost_value above stays in raw VND — used for
        # info["total_cost"] and every dashboard/eval number, untouched).
        # Added because 6 straight retrains all failed in the same pattern:
        # AirPods (cheapest, PURCHASE_COST=4M) always learned to reorder
        # correctly, while iPhone/iPad/MacBook/Apple Watch (10-35M) never
        # did, regardless of which reward term was rescaled. That split
        # tracks price, not any of the specific penalties tuned so far —
        # a symptom of the 5 cost terms below spanning a >20x range in raw
        # VND across products, which likely made the high-price products'
        # already-noisy reward (from stochastic exploration during training)
        # too unstable for policy-gradient updates to average out. Dividing
        # by PURCHASE_COST puts every product's order_cost term back to
        # exactly `order_to_wh` (unitless "how many did I order"), removing
        # the price-level scale as a confound while preserving the relative
        # weight of order_cost vs. the other terms for a given product
        # (each penalty weight is already defined as a fraction of that
        # product's own PURCHASE_COST — see OVERSTOCK_WEIGHT/UNDERSTOCK_WEIGHT/
        # SHORTAGE_PENALTY in config.py — so this normalization is exact,
        # not approximate, for those terms).
        order_cost_pp = order_to_wh * PURCHASE_COST
        wh_transport_pp = order_to_wh * WH_TRANSPORT_COST
        retail_transport_pp = transfer_to_retail * RETAIL_TRANSPORT_COST
        wh_storage_pp = self.warehouse_inventory * WH_STORAGE_COST
        retail_storage_pp = self.retail_inventory * RETAIL_STORAGE_COST
        shortage_penalty_pp = shortage * SHORTAGE_PENALTY
        overstock_penalty_pp = overstock_units * OVERSTOCK_WEIGHT
        understock_penalty_pp = understock_units * UNDERSTOCK_WEIGHT
        restock_bonus_pp = restock_credit * UNDERSTOCK_WEIGHT * REPLENISHMENT_CYCLE_DAYS
        sales_revenue_pp = sales * PURCHASE_COST * MARGIN_MULTIPLIER
        fill_efficiency_bonus_pp = (
            fill_efficiency_score * (0.15 * target_buffer) * FILL_EFFICIENCY_WEIGHT
        )

        cost_per_product = (
            order_cost_pp
            + wh_storage_pp
            + retail_storage_pp
            + wh_transport_pp
            + retail_transport_pp
            + shortage_penalty_pp
            + overstock_penalty_pp
            + understock_penalty_pp
            - fill_efficiency_bonus_pp
            - restock_bonus_pp
            - sales_revenue_pp
        )
        normalized_total_cost = np.sum(cost_per_product / PURCHASE_COST)

        reward = -normalized_total_cost * REWARD_SCALE_NORM

        self.day += 1
        self.done = self.day >= EPISODE_LENGTH

        self.daily_budget_remaining = DAILY_BUDGET
        self.transport_capacity_remaining = TRANSPORT_CAPACITY

        self.current_demand = self.demand_generator.generate(self.day)

        next_state = self._get_state()
        if len(next_state) != self.observation_space.shape[0]:
            raise ValueError(
                f"_get_state() length {len(next_state)} != declared "
                f"observation_space shape {self.observation_space.shape[0]}"
            )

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
            "overstock_penalty": overstock_penalty,
            "overstock_units": np.sum(overstock_units),
            "understock_penalty": understock_penalty,
            "understock_units": np.sum(understock_units),
            "restock_bonus": restock_bonus,
            "fill_efficiency_bonus": fill_efficiency_bonus,
            "fill_efficiency_score": fill_efficiency_score,
            "sales_revenue": sales_revenue,
            "sales_units": np.sum(sales),
            "total_cost": total_cost_value,
            "stockout": stockout_count,
            "stockout_ratio": stockout_count / NUM_PRODUCTS,
            "shortage_units": np.sum(shortage),
            "wh_inventory_level": np.mean(self.warehouse_inventory),
            "retail_inventory_level": np.mean(self.retail_inventory),
            "wh_cartons_occupied": np.sum(
                self.warehouse_inventory / UNITS_PER_CARTON
            ),
            "wh_cartons_occupied_per_product": (
                self.warehouse_inventory / UNITS_PER_CARTON
            ),
            "wh_cartons_total": TOTAL_WAREHOUSE_CARTONS,
        }

        return next_state, reward, self.done, info
