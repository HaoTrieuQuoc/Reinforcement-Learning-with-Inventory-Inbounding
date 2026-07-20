"""
weekly_retail_env.py
Single-echelon retail store that orders ONCE PER WEEK from the distributor.
Between orders, daily demand depletes inventory.
Storage cost is high (retail space is expensive) — the agent must balance
ordering enough to meet demand vs. paying rent on excess stock.
"""
import numpy as np
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator

# ---- HIGH retail storage cost (0.1 % of product value / day) ----
# Reflects the high cost of prime retail space
RETAIL_STORAGE_COST_DAY = np.array([
    25000,   # iPhone   25M x 0.001
    18000,   # iPad     18M x 0.001
    35000,   # MacBook  35M x 0.001
    10000,   # Watch    10M x 0.001
    4000,    # AirPods   4M x 0.001
], dtype=np.float32)

# ---- Shortage penalty: 1.5x purchase cost ----
# Represents lost profit + customer dissatisfaction
SHORTAGE_PENALTY_UNIT = (PURCHASE_COST * 1.5).astype(np.float32)

PLAN_DAYS = 7

# ---- Retail store floor area for a small Apple reseller ----
# A small store in Viet Nam (like a mall kiosk) has ~15-20 m² for storage
RETAIL_FOOTPRINT_M2 = np.array([
    0.10,   # iPhone
    0.20,   # iPad
    0.35,   # MacBook
    0.08,   # Watch
    0.04,   # AirPods
], dtype=np.float32)
RETAIL_STORE_AREA_M2 = 25.0   # backroom: initial stock ~87%

# ---- Retail prices (VND) for revenue calculation ----
RETAIL_PRICE = (PURCHASE_COST * MARGIN_MULTIPLIER).astype(np.float32)

# ---- Margin-per-m² economics (product-mix allocation reward) ----
# margin_per_m2[p] = profit margin earned per m² of retail footprint a unit
# occupies — how much a product is "worth" per unit of scarce floor space.
# Derived here (not config.py) for the same reason RETAIL_PRICE is: it
# depends on RETAIL_FOOTPRINT_M2, which only exists in this module (this
# module already does `from config import *`; config.py importing this
# module back would be circular).
MARGIN_PER_M2 = (PURCHASE_COST * (MARGIN_MULTIPLIER - 1.0) / RETAIL_FOOTPRINT_M2).astype(np.float32)

# Weight on the margin-per-m² bonus term in the weekly reward. Sized via
# experiments/ablate_margin_weight.py's ablation (outputs/phase1_margin_weight_ablation.json):
# a measured (not guessed) unweighted bonus magnitude of ~8.1e9 VND/week at
# weight=1 vs. the SAC baseline's ~4.8e8 VND/week weekly profit
# (outputs/phase1_diagnostic.json) gives a profit-preserving ratio of
# ~0.059; candidates {0.0296, 0.0592, 0.1185} (0.5x/1x/2x that ratio) were
# ablated with a freshly trained Q-learning agent per candidate. All three
# produced identical profit/stockout in that ablation — expected, since
# this runs before Phase 2's tabular-attribution fix and Q-learning's
# reward/5 split (agent/q_learning.py:89) dilutes the signal too much for
# 80 training episodes to differentiate between weights yet. Picked the
# smallest (most conservative) candidate: at 0.0296, the bonus magnitude
# (~240M VND/week) sits well below weekly profit (~479M), a meaningful
# nudge without dominating; 0.1185 would already reach ~2x profit magnitude.
# Revisit after Phase 2's fix if Phase 3's full retrain shows this is too
# weak to shift product mix.
MARGIN_BONUS_WEIGHT = 0.0296

def _cap(x, hi):
    return np.minimum(np.maximum(x, 0), hi)


class WeeklyRetailEnv:
    """Weekly ordering environment for a single retail store."""

    def __init__(self, demand_generator=None):
        self.dg = demand_generator or HolidayDemandGenerator()
        self.reset()

    # ---- state helpers ----
    def _state(self, forecast):
        # forecast = predicted demand for the next PLAN_DAYS (length 5 or 5×d)
        inv_norm = self.inventory / MAX_CAPACITY
        fc_norm = forecast / 100.0
        return np.concatenate([
            inv_norm,
            fc_norm,
            PURCHASE_COST / 50_000_000.0,
            RETAIL_STORAGE_COST_DAY / 50000.0,
            SHORTAGE_PENALTY_UNIT / 1_000_000.0,
            [self.day / EPISODE_LENGTH],
        ]).astype(np.float32)                             # → 5+5+5+5+5+1 = 26

    def reset(self):
        self.day = 0
        self.inventory = INITIAL_INVENTORY.copy()
        self.done = False
        return self._state(self._weekly_forecast())

    def _weekly_forecast(self):
        """Return total demand expected over the next PLAN_DAYS."""
        return np.array([self.dg.generate(self.day + d) for d in range(PLAN_DAYS)]).sum(axis=0).astype(np.float32)

    # ---- main step (called ONCE per week) ----
    def step(self, order_qty):
        """
        order_qty : np.array shape (5,) – how many units of each product to order.
        The environment then rolls forward PLAN_DAYS days.
        Returns: (next_state, reward, done, info)
        """
        order_qty_requested = np.round(order_qty).astype(np.int32)
        order_clipped_by_max_order = bool(np.any(order_qty_requested > MAX_ORDER))
        order_qty = _cap(order_qty_requested, MAX_ORDER)

        # ---- Enforce retail store m² capacity ----
        current_m2 = np.sum(self.inventory * RETAIL_FOOTPRINT_M2)
        order_m2 = np.sum(order_qty * RETAIL_FOOTPRINT_M2)
        order_clipped_by_footprint = bool(current_m2 + order_m2 > RETAIL_STORE_AREA_M2)
        if order_clipped_by_footprint:
            scale = max(RETAIL_STORE_AREA_M2 - current_m2, 0) / max(order_m2, 1)
            order_qty = np.floor(order_qty * scale).astype(np.int32)

        # ---- Day 0: place order & receive immediately ----
        procurement_cost_pp = order_qty * PURCHASE_COST * PROCUREMENT_WEIGHT
        procurement_cost = np.sum(procurement_cost_pp)
        self.inventory = _cap(self.inventory + order_qty, MAX_CAPACITY)
        retail_m2_after_order = float(np.sum(self.inventory * RETAIL_FOOTPRINT_M2))

        week_costs = {
            "procurement": procurement_cost,
            "storage": 0.0,
            "shortage": 0.0,
        }
        storage_cost_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        shortage_cost_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        shortage_units_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        revenue_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        sold_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        week_shortage_units = 0
        week_revenue = 0.0
        week_sold_units = 0
        peak_demand_day = 0
        peak_demand_val = 0

        for step_in_week in range(PLAN_DAYS):
            demand = self.dg.generate(self.day)
            daily_peak = demand.sum()
            if daily_peak > peak_demand_val:
                peak_demand_val = daily_peak
                peak_demand_day = self.day

            # sell
            sold = np.minimum(self.inventory, demand)
            revenue_pp += sold * RETAIL_PRICE
            week_revenue += np.sum(sold * RETAIL_PRICE)
            sold_pp += sold
            week_sold_units += int(np.sum(sold))
            shortage = np.maximum(demand - sold, 0)
            week_shortage_units += shortage.sum()
            shortage_units_pp += shortage
            shortage_cost_pp += shortage * SHORTAGE_PENALTY_UNIT
            week_costs["shortage"] += np.sum(shortage * SHORTAGE_PENALTY_UNIT)
            self.inventory -= sold

            # storage (charged on end-of-day inventory)
            storage_cost_pp += self.inventory * RETAIL_STORAGE_COST_DAY
            week_costs["storage"] += np.sum(self.inventory * RETAIL_STORAGE_COST_DAY)

            self.day += 1
            if self.day >= EPISODE_LENGTH:
                self.done = True
                break

        total = week_costs["procurement"] + week_costs["storage"] + week_costs["shortage"]
        margin_bonus_pp = sold_pp * MARGIN_PER_M2 * MARGIN_BONUS_WEIGHT
        margin_bonus = float(np.sum(margin_bonus_pp))
        profit = float(week_revenue - total) + margin_bonus
        reward = profit * REWARD_SCALE

        # Per-product reward breakdown (profit share + margin bonus, scaled
        # identically to `reward`) — sums to `reward`. This is the contract
        # the tabular agents' attribution fix consumes instead of splitting
        # the scalar reward evenly across products.
        profit_pp = revenue_pp - procurement_cost_pp - storage_cost_pp - shortage_cost_pp + margin_bonus_pp
        per_product_reward = (profit_pp * REWARD_SCALE).astype(np.float32)

        # build info
        retail_m2_used = np.sum(self.inventory * RETAIL_FOOTPRINT_M2)
        info = {
            "order_qty": order_qty,
            "procurement": week_costs["procurement"],
            "storage": week_costs["storage"],
            "shortage": week_costs["shortage"],
            "revenue": float(week_revenue),
            "sold_units": week_sold_units,
            "total_cost": total,
            "stockout_units": int(week_shortage_units),
            "inventory_after": self.inventory.copy(),
            "retail_m2_used": float(retail_m2_used),
            "retail_m2_after_order": retail_m2_after_order,
            "retail_m2_capacity": RETAIL_STORE_AREA_M2,
            "retail_m2_pct": float(retail_m2_after_order / RETAIL_STORE_AREA_M2 * 100),
            "inventory_footprint": (self.inventory * RETAIL_FOOTPRINT_M2).tolist(),
            "order_clipped_by_max_order": order_clipped_by_max_order,
            "order_clipped_by_footprint": order_clipped_by_footprint,
            "margin_bonus": margin_bonus,
            "per_product_reward": per_product_reward,
            "stockout_units_pp": shortage_units_pp.astype(np.float32),
        }

        # state for next decision
        next_state = self._state(self._weekly_forecast()) if not self.done else np.zeros(26)
        return next_state, reward, self.done, info
