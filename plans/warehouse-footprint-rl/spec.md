# Spec: Physical Footprint & Overstock-Aware Inventory RL

**Date:** 2026-07-16
**Status:** Draft

---

## Problem Statement

The current RL environment (`env/multi_echelon_env.py`) models warehouse capacity as a raw unit count per product, treating a MacBook and a pair of AirPods as occupying the same "space" if their quantities match. This does not reflect real warehouse constraints, which are bounded by physical floor/shelf area (m²). Additionally, the reward function only discourages excess inventory indirectly through daily storage cost, with no explicit signal that "overstock beyond what's needed" is a distinct failure mode alongside "stockout." This makes it hard to reason about — and hard to explain to a stakeholder — whether the agent is actually solving "order enough, but not too much."

---

## User Stories

- **[P1]** As the project owner, I want warehouse capacity to be constrained by product footprint (m²) instead of raw unit count, so that the agent's ordering decisions reflect real physical space trade-offs (e.g. MacBooks consume much more shelf space per unit than AirPods).
  Accepted when: `MultiEchelonEnv` capacity check uses `sum(inventory_i * footprint_i) <= warehouse_area_m2` instead of `inventory_i <= capacity_units_i`.

- **[P1]** As the project owner, I want an explicit overstock penalty in the reward function, separate from storage cost, so the agent is directly penalized for holding inventory beyond a defined target buffer per product.
  Accepted when: `info` dict from `env.step()` reports a distinct `overstock_penalty` / `overstock_units` value, and it is included in the total reward calculation.

- **[P1]** As a viewer of the Streamlit dashboard, I want to see warehouse fill level broken down per product (in m² and % of allocated area), so I can tell at a glance which products are near capacity vs. which have slack.
  Accepted when: `ui/app.py` renders a per-product floor-plan/bar view showing occupied vs. total m², updated for the selected simulation day — not just a single aggregate fill bar.

- **[P2]** As the project owner, I want the agent retrained under the new footprint + overstock reward and the results compared against the current baseline (0% stockout, cost baseline from existing `outputs/actor.pth`), so I can confirm the new formulation doesn't regress performance.
  Accepted when: a before/after comparison (stockout rate, total cost, overstock incidents) is produced from running both agents over the same demand scenario.

- **[P3]** _(out of scope — noted for future)_ Real-time animated, game-like warehouse UI with custom Streamlit component (canvas/JS), drag-and-drop interaction, moving crate animations.

---

## Functional Requirements

1. FR-01: Add a `FOOTPRINT_M2` array (m² per unit, per product) and a `WAREHOUSE_AREA_M2` scalar (total warehouse floor area) to `config.py`, using clearly-labeled estimated placeholder values.
2. FR-02: Replace the unit-count warehouse capacity check in `MultiEchelonEnv.step()`/`reset()` with an area-based check: total occupied area (`sum(warehouse_inventory * FOOTPRINT_M2)`) must not exceed `WAREHOUSE_AREA_M2`; incoming orders that would exceed it are scaled down (mirroring the existing budget/transport scaling pattern already in `step()`).
3. FR-03: Define target buffer per product, **applied to `warehouse_inventory`** (the pool actually constrained by footprint m², not `retail_inventory`), as `target_buffer_i = MIN_INVENTORY_i + BUFFER_MULTIPLIER_i * avg_daily_demand_i * REPLENISHMENT_CYCLE_DAYS`, where `BUFFER_MULTIPLIER_i` is a **per-product, business-tunable constant** in `config.py` (not a single hardcoded global value) — different retail locations/products can have unpredictable peak demand, so the multiplier must be adjustable per product rather than baked in as one universal number. `REPLENISHMENT_CYCLE_DAYS` (new constant, default 20) represents how many days of demand the *warehouse* should buffer to cover its own restocking cycle — this is intentionally **not** `WH_TO_RETAIL_LEAD_TIME` (2 days), which is only the short warehouse→retail transit time and is far too small to size a warehouse-level buffer (using it would make nearly all warehouse stock register as "overstock" at all times, since normal operating levels like `WAREHOUSE_INITIAL` are in the hundreds of units).
4. FR-04: Add an `overstock_penalty` term to the reward, computed against **`warehouse_inventory`**: `sum(max(0, warehouse_inventory_i - target_buffer_i) * overstock_weight_i)`, reported separately in the `info` dict (`overstock_penalty`, `overstock_units`) alongside existing `shortage_cost`/`shortage_units`. (Retail-level overstock is out of scope for this spec — `MIN_INVENTORY` continues to serve only its existing role as the retail stockout floor.)
5. FR-05: Update `_get_state()` observation vector to normalize warehouse inventory by area-based capacity rather than unit-count capacity, keeping state_dim consistent (or updating `state_dim` calculation if the vector shape changes).
6. FR-06: Update `ui/app.py` to show a per-product warehouse panel: occupied m² / total allocated m² per product, replacing or supplementing the current single aggregate `wh_fill` bar.
7. FR-07: Retrain `SACAlphaLR` under the new environment (existing `outputs/actor.pth` is expected to be incompatible if observation/action shapes change) and save a new checkpoint.

---

## Non-Functional Requirements

- Performance: Streamlit simulation run for 365 days must still complete within the same order of magnitude as today (no perceptible added latency from the per-product floor-plan rendering).
- Correctness: Area-based capacity constraint must never allow `sum(inventory_i * footprint_i) > WAREHOUSE_AREA_M2` after any `step()` call (hard invariant, testable).
- Maintainability: Footprint and buffer-target values must be defined in `config.py` as named, commented constants (not inline magic numbers), so they can be swapped for real measurements later without touching env logic.

---

## Success Criteria

- [ ] Area constraint holds: no simulation day where occupied warehouse area exceeds `WAREHOUSE_AREA_M2`.
- [ ] Overstock penalty is visibly non-zero and responsive: a scenario with deliberately excessive ordering shows `overstock_penalty` > 0 in `info`, and the trained agent's average overstock units are lower than a random/greedy baseline.
- [ ] Retrained agent maintains stockout rate at or below the current baseline (0% in existing README/UI claims) while keeping total cost within a reasonable band (no large regression) of the current baseline.
- [ ] UI shows per-product occupied/total m² for all 5 products on every simulated day, matching the underlying env state (spot-checked against `info`/env values).

---

## Out of Scope

- Real-time animated / game-like warehouse UI (custom Streamlit component, drag-drop, canvas animation) — deferred to a follow-up spec after this one ships.
- Sourcing real warehouse area or real product box/pallet footprint measurements — this spec uses labeled estimated placeholder values.
- Adding new products beyond the current 5 (iPhone, iPad, MacBook, Apple Watch, AirPods).
- Changing the 2-echelon structure (Distributor → Warehouse → Retail) or adding new echelons.

---

## Assumptions

- Estimated footprint (m²/unit) and total warehouse area values are illustrative placeholders based on reasonable real-world box/pallet size approximations, not measured data — if real values differ significantly, the retrained policy's specific numbers (not the approach) will need to be redone.
- The existing trained checkpoint (`outputs/actor.pth`) does not need to be preserved/compatible; retraining from scratch is acceptable.
- SAC hyperparameters (learning rates, `REWARD_SCALE`, `tau`, `gamma` in `agent/sac_alphalr.py`) may need re-tuning once the new overstock penalty term changes reward scale/distribution — this is expected, not a regression.

---

## Resolved Design Decisions

- **Footprint values (m²/unit, estimated placeholders):** iPhone 0.020, iPad 0.035, MacBook 0.060, Apple Watch 0.010, AirPods 0.008. At the old max-capacity mix (`WAREHOUSE_CAPACITY = [500, 400, 200, 300, 800]`), total footprint ≈ 45.4 m².
- **`WAREHOUSE_AREA_M2 = 40`** — deliberately ~12% tighter than the old full-capacity footprint (45.4 m²), so the agent cannot simply hold every product at its old max simultaneously and must genuinely trade off floor space between products.
- **Target buffer formula:** `target_buffer_i = MIN_INVENTORY_i + BUFFER_MULTIPLIER_i * avg_daily_demand_i * REPLENISHMENT_CYCLE_DAYS`, applied to `warehouse_inventory` (see FR-03/FR-04). `BUFFER_MULTIPLIER_i` ships as a per-product array in `config.py` (suggested default 1.5 for all products, business can tune per product later) — not a single hardcoded constant, since peak demand unpredictability varies by product/retail location. `REPLENISHMENT_CYCLE_DAYS = 20` (new constant, distinct from the 2-day `WH_TO_RETAIL_LEAD_TIME`).
- **`AVG_DAILY_DEMAND` per product:** `[5, 3, 1, 2, 6]` (iPhone, iPad, MacBook, AppleWatch, AirPods) — taken directly from `HolidayDemandGenerator.mean` in `env/advanced_demand_generator.py`, which is the default demand generator (`base_mean` is identical across all three generator variants in that file). A static per-product config constant, not a live-computed average, since the generator's true mean isn't otherwise exposed.
- **Sanity check with these numbers:** at `BUFFER_MULTIPLIER=1.5` and `REPLENISHMENT_CYCLE_DAYS=20`, target buffers come out to iPhone 170, iPad 105, MacBook 38, AppleWatch 70, AirPods 210 — closely tracking `WAREHOUSE_INITIAL = [150, 100, 50, 80, 200]`, confirming these constants produce a buffer in the right order of magnitude for real warehouse operating levels (unlike the rejected 2-day lead-time version, which would have produced buffers 5-10x too small).

## [NEEDS CLARIFICATION]

- [ ] Real (non-estimated) product footprint and warehouse area measurements — current values are placeholders per the Assumptions section, to be swapped in when real data is available.
