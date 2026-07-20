"""
weekly_retail_env.py
Single-echelon retail store with two scheduled replenishments per week.
Daily demand depletes inventory between the day-0 and day-3 deliveries.
Storage cost is modeled as an annual inventory carrying rate — the agent must
balance ordering enough to meet demand against holding capital and stock risk.
"""
import numpy as np
from config import *
from env.advanced_demand_generator import HolidayDemandGenerator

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
# The service/replenishment redesign retires this as the runtime default. The
# completed economics ablation selected margin_bonus_weight=0.0, and the first
# two-delivery SAC retrain with 0.0296 produced a severe MacBook service skew
# (77.7% fill while Watch was 99.8%) plus 4.55 mean ending inventory days.
# Keep the formula and instance override for controlled paper ablations, but do
# not mix the old product-mix objective into the new balanced-service policy.
MARGIN_BONUS_WEIGHT = 0.0

def _cap(x, hi):
    return np.minimum(np.maximum(x, 0), hi)


def _validated_rate(name, value, default):
    rate = float(default if value is None else value)
    if not np.isfinite(rate) or rate < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return rate


class WeeklyRetailEnv:
    """Weekly ordering environment for a single retail store."""

    state_dim = 26
    action_dim = NUM_PRODUCTS

    def __init__(
        self,
        demand_generator=None,
        *,
        shortage_penalty_rate=None,
        annual_carrying_rate=None,
        margin_bonus_weight=None,
    ):
        self.dg = demand_generator or HolidayDemandGenerator()
        self.shortage_penalty_rate = _validated_rate(
            "shortage_penalty_rate", shortage_penalty_rate, SHORTAGE_PENALTY_RATE
        )
        self.annual_carrying_rate = _validated_rate(
            "annual_carrying_rate",
            annual_carrying_rate,
            INVENTORY_CARRYING_RATE_ANNUAL,
        )
        self.margin_bonus_weight = _validated_rate(
            "margin_bonus_weight", margin_bonus_weight, MARGIN_BONUS_WEIGHT
        )
        self.shortage_penalty = (
            PURCHASE_COST * self.shortage_penalty_rate
        ).astype(np.float32)
        self.retail_storage_cost_day = (
            PURCHASE_COST * self.annual_carrying_rate / 365.0
        ).astype(np.float32)
        self.reset()

    def effective_economics(self):
        """Return copies of the economic values actually used by this env."""
        return {
            "shortage_penalty_rate": self.shortage_penalty_rate,
            "annual_carrying_rate": self.annual_carrying_rate,
            "margin_bonus_weight": self.margin_bonus_weight,
            "purchase_cost": PURCHASE_COST.copy(),
            "retail_price": RETAIL_PRICE.copy(),
            "shortage_penalty": self.shortage_penalty.copy(),
            "retail_storage_cost_day": self.retail_storage_cost_day.copy(),
        }

    # ---- state helpers ----
    def _state(self, forecast):
        # forecast = predicted demand for the next PLAN_DAYS (length 5 or 5×d)
        inv_norm = self.inventory / MAX_CAPACITY
        fc_norm = forecast / 100.0
        return np.concatenate([
            inv_norm,
            fc_norm,
            PURCHASE_COST / 50_000_000.0,
            self.retail_storage_cost_day / 50000.0,
            self.shortage_penalty / 1_000_000.0,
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

    def _apply_replenishment(self, order_qty):
        """Receive one scheduled delivery without ever exceeding 25 m².

        The policy action is interpreted as units *per delivery*. Product and
        floor-capacity clipping are recomputed at each delivery, so stock sold
        during the first half of the week frees real space for the midweek
        delivery. Procurement is charged only for units that actually enter
        inventory.
        """
        requested = np.round(order_qty).astype(np.int32)
        clipped_by_max_order = bool(np.any(requested > MAX_ORDER))
        bounded = _cap(requested, MAX_ORDER).astype(np.int32)

        remaining_product_capacity = np.maximum(
            np.floor(MAX_CAPACITY - self.inventory), 0
        ).astype(np.int32)
        clipped_by_product_capacity = bool(
            np.any(bounded > remaining_product_capacity)
        )
        delivered = np.minimum(bounded, remaining_product_capacity)

        current_m2 = float(np.sum(self.inventory * RETAIL_FOOTPRINT_M2))
        delivery_m2 = float(np.sum(delivered * RETAIL_FOOTPRINT_M2))
        clipped_by_footprint = bool(
            current_m2 + delivery_m2 > RETAIL_STORE_AREA_M2 + 1e-6
        )
        if clipped_by_footprint:
            available_m2 = max(RETAIL_STORE_AREA_M2 - current_m2, 0.0)
            scale = available_m2 / max(delivery_m2, 1e-12)
            delivered = np.floor(delivered * scale).astype(np.int32)

        self.inventory = _cap(self.inventory + delivered, MAX_CAPACITY)
        inventory_after = self.inventory.copy()
        footprint_after = inventory_after * RETAIL_FOOTPRINT_M2
        return {
            "order_qty": delivered.astype(np.float32),
            "inventory_after": inventory_after,
            "inventory_footprint_after": footprint_after,
            "retail_m2_after": float(np.sum(footprint_after)),
            "clipped_by_max_order": clipped_by_max_order,
            "clipped_by_product_capacity": clipped_by_product_capacity,
            "clipped_by_footprint": clipped_by_footprint,
        }

    # ---- main step (called ONCE per week) ----
    def step(self, order_qty):
        """
        order_qty : np.array shape (5,) – units per scheduled delivery for each product.
        The environment then rolls forward PLAN_DAYS days.
        Returns: (next_state, reward, done, info)
        """
        week_costs = {
            "procurement": 0.0,
            "storage": 0.0,
            "shortage": 0.0,
        }
        procurement_cost_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        storage_cost_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        shortage_cost_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        shortage_units_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        demand_units_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        stockout_days_pp = np.zeros(NUM_PRODUCTS, dtype=np.int32)
        revenue_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        sold_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        week_shortage_units = 0
        week_revenue = 0.0
        week_sold_units = 0
        peak_demand_day = 0
        peak_demand_val = 0
        replenishments = []

        for step_in_week in range(PLAN_DAYS):
            if step_in_week in RETAIL_REPLENISHMENT_DAYS:
                event = self._apply_replenishment(order_qty)
                event["day_in_week"] = step_in_week
                replenishments.append(event)
                event_procurement_pp = (
                    event["order_qty"] * PURCHASE_COST * PROCUREMENT_WEIGHT
                )
                procurement_cost_pp += event_procurement_pp
                week_costs["procurement"] += float(np.sum(event_procurement_pp))

            demand = self.dg.generate(self.day)
            demand_units_pp += demand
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
            stockout_days_pp += (shortage > 0).astype(np.int32)
            week_shortage_units += shortage.sum()
            shortage_units_pp += shortage
            shortage_cost_pp += shortage * self.shortage_penalty
            week_costs["shortage"] += np.sum(shortage * self.shortage_penalty)
            self.inventory -= sold

            # storage (charged on end-of-day inventory)
            storage_cost_pp += self.inventory * self.retail_storage_cost_day
            week_costs["storage"] += np.sum(self.inventory * self.retail_storage_cost_day)

            self.day += 1
            if self.day >= EPISODE_LENGTH:
                self.done = True
                break

        if not replenishments:
            raise RuntimeError("weekly step must execute at least one replenishment")
        initial_event = replenishments[0]
        midweek_event = replenishments[1] if len(replenishments) > 1 else None
        zero_order = np.zeros(NUM_PRODUCTS, dtype=np.float32)
        inventory_after_order = initial_event["inventory_after"]
        inventory_footprint_after_order = initial_event["inventory_footprint_after"]
        retail_m2_after_order = initial_event["retail_m2_after"]
        inventory_after_midweek_order = (
            midweek_event["inventory_after"] if midweek_event else inventory_after_order.copy()
        )
        inventory_footprint_after_midweek_order = (
            midweek_event["inventory_footprint_after"]
            if midweek_event
            else inventory_footprint_after_order.copy()
        )
        retail_m2_after_midweek_order = (
            midweek_event["retail_m2_after"] if midweek_event else retail_m2_after_order
        )
        order_qty_initial = initial_event["order_qty"]
        order_qty_midweek = midweek_event["order_qty"] if midweek_event else zero_order
        order_qty_total = np.sum(
            [event["order_qty"] for event in replenishments], axis=0
        ).astype(np.float32)
        order_clipped_by_max_order = any(
            event["clipped_by_max_order"] for event in replenishments
        )
        order_clipped_by_product_capacity = any(
            event["clipped_by_product_capacity"] for event in replenishments
        )
        order_clipped_by_footprint = any(
            event["clipped_by_footprint"] for event in replenishments
        )

        total = week_costs["procurement"] + week_costs["storage"] + week_costs["shortage"]
        margin_bonus_pp = sold_pp * MARGIN_PER_M2 * self.margin_bonus_weight
        margin_bonus = float(np.sum(margin_bonus_pp))
        stockout_excess = max(
            float(week_shortage_units) - WEEKLY_STOCKOUT_TARGET_UNITS, 0.0
        )
        service_penalty_per_unit = (
            float(np.mean(PURCHASE_COST)) * SERVICE_EXCESS_PENALTY_RATE
        )
        service_excess_penalty = (
            service_penalty_per_unit
            * stockout_excess**2
            / WEEKLY_STOCKOUT_TARGET_UNITS
        )
        if week_shortage_units > 0:
            service_excess_penalty_pp = (
                shortage_units_pp / float(week_shortage_units)
            ) * service_excess_penalty
        else:
            service_excess_penalty_pp = np.zeros(NUM_PRODUCTS, dtype=np.float64)
        allowed_shortage_pp = demand_units_pp * (1.0 - WARNING_FILL_RATE)
        fill_gap_excess_pp = np.maximum(
            shortage_units_pp - allowed_shortage_pp, 0.0
        )
        service_fill_gap_penalty_pp = (
            PURCHASE_COST
            * SERVICE_FILL_GAP_PENALTY_RATE
            * np.square(fill_gap_excess_pp)
            / np.maximum(allowed_shortage_pp, 1.0)
        )
        service_fill_gap_penalty = float(np.sum(service_fill_gap_penalty_pp))
        service_reward_penalty_pp = (
            service_excess_penalty_pp + service_fill_gap_penalty_pp
        )
        service_reward_penalty = (
            service_excess_penalty + service_fill_gap_penalty
        )
        reference_daily_demand = np.asarray(
            getattr(self.dg, "mean", BUSINESS_CONFIG["normal_daily_demand"]),
            dtype=np.float64,
        )
        if reference_daily_demand.shape != (NUM_PRODUCTS,):
            reference_daily_demand = np.asarray(
                BUSINESS_CONFIG["normal_daily_demand"], dtype=np.float64
            )
        target_end_inventory_pp = (
            reference_daily_demand * TARGET_MAX_END_INVENTORY_DAYS
        )
        inventory_excess_units_pp = np.maximum(
            self.inventory - target_end_inventory_pp, 0.0
        )
        inventory_excess_penalty_pp = (
            PURCHASE_COST
            * INVENTORY_EXCESS_PENALTY_RATE
            * np.square(inventory_excess_units_pp)
            / np.maximum(target_end_inventory_pp, 1.0)
        )
        inventory_excess_penalty = float(np.sum(inventory_excess_penalty_pp))
        reward_shaping_penalty_pp = (
            service_reward_penalty_pp + inventory_excess_penalty_pp
        )
        reward_shaping_penalty = (
            service_reward_penalty + inventory_excess_penalty
        )
        shaped_profit = (
            float(week_revenue - total)
            + margin_bonus
            - reward_shaping_penalty
        )
        reward = shaped_profit * REWARD_SCALE

        # Per-product reward breakdown (profit share + margin bonus, scaled
        # identically to `reward`) — sums to `reward`. This is the contract
        # the tabular agents' attribution fix consumes instead of splitting
        # the scalar reward evenly across products.
        profit_pp = (
            revenue_pp
            - procurement_cost_pp
            - storage_cost_pp
            - shortage_cost_pp
            + margin_bonus_pp
            - reward_shaping_penalty_pp
        )
        per_product_reward = (profit_pp * REWARD_SCALE).astype(np.float32)

        fill_rate_pp = np.divide(
            sold_pp,
            demand_units_pp,
            out=np.ones_like(sold_pp),
            where=demand_units_pp > 0,
        )
        total_demand = float(np.sum(demand_units_pp))
        fill_rate_total = float(np.sum(sold_pp) / total_demand) if total_demand else 1.0
        inventory_days_pp = np.divide(
            self.inventory,
            np.maximum(reference_daily_demand, 1e-6),
        )

        # build info
        retail_m2_used = np.sum(self.inventory * RETAIL_FOOTPRINT_M2)
        info = {
            "order_qty": order_qty_total,
            "order_qty_initial": order_qty_initial,
            "order_qty_midweek": order_qty_midweek,
            "replenishments_per_week": len(replenishments),
            "replenishment_days": [event["day_in_week"] for event in replenishments],
            "procurement": week_costs["procurement"],
            "storage": week_costs["storage"],
            "shortage": week_costs["shortage"],
            "revenue": float(week_revenue),
            "sold_units": week_sold_units,
            "total_cost": total,
            "stockout_units": int(week_shortage_units),
            "inventory_after_order": inventory_after_order,
            "inventory_after_midweek_order": inventory_after_midweek_order,
            "inventory_after": self.inventory.copy(),
            "retail_m2_used": float(retail_m2_used),
            "retail_m2_after_order": retail_m2_after_order,
            "retail_m2_after_midweek_order": retail_m2_after_midweek_order,
            "retail_m2_peak_after_replenishment": max(
                event["retail_m2_after"] for event in replenishments
            ),
            "retail_m2_capacity": RETAIL_STORE_AREA_M2,
            "retail_m2_pct": float(retail_m2_after_order / RETAIL_STORE_AREA_M2 * 100),
            "inventory_footprint": (self.inventory * RETAIL_FOOTPRINT_M2).tolist(),
            # Per-product footprint right after restocking, before the week's
            # sales deplete it — mirrors retail_m2_after_order (already the
            # scalar version of this same snapshot) so UI elements that show
            # "how full is the warehouse" agree with each other instead of
            # mixing this pre-sales moment with inventory_footprint's
            # post-sales, end-of-week moment.
            "inventory_footprint_after_order": inventory_footprint_after_order.tolist(),
            "inventory_footprint_after_midweek_order": inventory_footprint_after_midweek_order.tolist(),
            "order_clipped_by_max_order": order_clipped_by_max_order,
            "order_clipped_by_product_capacity": order_clipped_by_product_capacity,
            "order_clipped_by_footprint": order_clipped_by_footprint,
            "margin_bonus": margin_bonus,
            "service_excess_penalty": float(service_excess_penalty),
            "service_excess_penalty_pp": service_excess_penalty_pp.astype(np.float32),
            "service_fill_gap_penalty": service_fill_gap_penalty,
            "service_fill_gap_penalty_pp": service_fill_gap_penalty_pp.astype(np.float32),
            "service_reward_penalty": float(service_reward_penalty),
            "service_reward_penalty_pp": service_reward_penalty_pp.astype(np.float32),
            "inventory_excess_penalty": inventory_excess_penalty,
            "inventory_excess_penalty_pp": inventory_excess_penalty_pp.astype(np.float32),
            "inventory_excess_units_pp": inventory_excess_units_pp.astype(np.float32),
            "reward_shaping_penalty": float(reward_shaping_penalty),
            "reward_shaping_penalty_pp": reward_shaping_penalty_pp.astype(np.float32),
            "weekly_stockout_target_units": WEEKLY_STOCKOUT_TARGET_UNITS,
            "per_product_reward": per_product_reward,
            "stockout_units_pp": shortage_units_pp.astype(np.float32),
            "shortage_cost_pp": shortage_cost_pp.astype(np.float32),
            "demand_units_pp": demand_units_pp.astype(np.float32),
            "sold_units_pp": sold_pp.astype(np.float32),
            "fill_rate_pp": fill_rate_pp.astype(np.float32),
            "fill_rate_total": fill_rate_total,
            "inventory_days_pp": inventory_days_pp.astype(np.float32),
            "stockout_days_pp": stockout_days_pp,
            "service_target_fill_rate": TARGET_FILL_RATE,
            "target_max_inventory_days": TARGET_MAX_END_INVENTORY_DAYS,
        }

        # state for next decision
        next_state = self._state(self._weekly_forecast()) if not self.done else np.zeros(26)
        return next_state, reward, self.done, info
