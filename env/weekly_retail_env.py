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
RETAIL_STORAGE_COST_DAY = np.array([
    25000,   # iPhone   25M x 0.001
    18000,   # iPad     18M x 0.001
    35000,   # MacBook  35M x 0.001
    10000,   # Watch    10M x 0.001
    4000,    # AirPods   4M x 0.001
], dtype=np.float32)

# ---- CRITICAL: shortage penalty >> purchase cost ----
# A shortage costs FAR MORE than the product itself (lost margin + customer
# churn + brand damage).  Set to 10× purchase cost so the agent will
# never stock out intentionally.
SHORTAGE_PENALTY_UNIT = np.array([
    250_000_000,   # iPhone   10 × 25M
    180_000_000,   # iPad     10 × 18M
    350_000_000,   # MacBook  10 × 35M
    100_000_000,   # Watch    10 × 10M
    40_000_000,    # AirPods  10 ×  4M
], dtype=np.float32)

PLAN_DAYS = 7          # one planning period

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
        order_qty = _cap(np.round(order_qty).astype(np.int32), MAX_ORDER)

        # ---- Day 0: place order & receive immediately ----
        procurement_cost = np.sum(order_qty * PURCHASE_COST * PROCUREMENT_WEIGHT)
        self.inventory = _cap(self.inventory + order_qty, MAX_CAPACITY)

        week_costs = {
            "procurement": procurement_cost,
            "storage": 0.0,
            "shortage": 0.0,
        }
        week_shortage_units = 0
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
            shortage = np.maximum(demand - sold, 0)
            week_shortage_units += shortage.sum()
            week_costs["shortage"] += np.sum(shortage * SHORTAGE_PENALTY_UNIT)
            self.inventory -= sold

            # storage (charged on end-of-day inventory)
            week_costs["storage"] += np.sum(self.inventory * RETAIL_STORAGE_COST_DAY)

            self.day += 1
            if self.day >= EPISODE_LENGTH:
                self.done = True
                break

        total = week_costs["procurement"] + week_costs["storage"] + week_costs["shortage"]
        reward = -total * REWARD_SCALE

        # build info
        info = {
            "order_qty": order_qty,
            "procurement": week_costs["procurement"],
            "storage": week_costs["storage"],
            "shortage": week_costs["shortage"],
            "total_cost": total,
            "stockout_units": int(week_shortage_units),
            "inventory_after": self.inventory.copy(),
        }

        # state for next decision
        next_state = self._state(self._weekly_forecast()) if not self.done else np.zeros(26)
        return next_state, reward, self.done, info
