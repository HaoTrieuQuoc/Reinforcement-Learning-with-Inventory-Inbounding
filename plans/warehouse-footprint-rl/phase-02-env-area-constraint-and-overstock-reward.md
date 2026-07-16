# Phase 2: Area Constraint, Overstock Penalty & State Update

Satisfies: FR-02, FR-03, FR-04, FR-05 (spec.md P1 stories — area-based capacity, explicit overstock penalty in reward/info, and the observation update that supports both).

## Requirements
`MultiEchelonEnv` enforces a hard warehouse floor-area cap instead of a raw unit-count cap, reports a distinct overstock penalty in its reward and `info` dict, and its observation vector reflects area-based (not unit-count-based) warehouse fill — all verified against a real-magnitude sanity check before any training happens.

## Steps
1. Replace the unit-count warehouse capacity check with an area-based check: compute total occupied floor area from current inventory plus the incoming order, and if it would exceed the warehouse's total area, scale the incoming order down proportionally (mirroring the existing budget/transport scaling pattern already used three times in the same function).
1b. Remove the old post-add hard clamp `self.warehouse_inventory = np.minimum(self.warehouse_inventory, WAREHOUSE_CAPACITY)` (currently right after inventory is added to the warehouse) — this is a *different* mechanism than the pre-add scale-down blocks (it truncates inventory that budget/transport costs were already charged for) and must not coexist with the new area-based scale-down, or capacity would be enforced twice against two different, contradictory notions of "capacity." Confirm `WAREHOUSE_CAPACITY` has no other remaining usages in `env/multi_echelon_env.py` after removal (Phase 4 handles its remaining usage in `ui/app.py`).
2. Compute each product's target inventory buffer **against `warehouse_inventory` specifically** (not `retail_inventory`) from `MIN_INVENTORY`, its per-product buffer multiplier, `AVG_DAILY_DEMAND`, and the new `REPLENISHMENT_CYCLE_DAYS` constant (not `WH_TO_RETAIL_LEAD_TIME` — see spec.md FR-03 for why), and use it to calculate how much of the current warehouse inventory counts as "overstock" beyond that buffer.
3. Add the overstock penalty (overstocked warehouse units times the per-product overstock weight) into the total daily cost that drives the reward, alongside the existing procurement/storage/transport/shortage costs.
4. Report the new overstock penalty and overstock unit counts as their own fields in the step's returned info, next to the existing shortage fields, so they're inspectable independent of the total reward.
5. Update the observation vector's warehouse-inventory feature to reflect fill relative to the new area-based capacity instead of the old raw unit-count capacity, and add whatever new normalized signal is needed for the agent to see how close it is to the area cap.
6. Keep the environment's declared observation size in sync with what it actually produces, and add a startup check that fails loudly if they ever drift apart again.
7. Before writing any training code, run a short scripted rollout under a random policy and log how much the overstock penalty contributes to the total daily cost, confirming it's neither negligible nor overwhelming relative to the other cost terms.
8. Manually drive a scenario with deliberately excessive ordering and confirm the overstock penalty and unit count respond visibly (nonzero, growing with the excess).

## Success Criteria
- No simulated day ever ends with total occupied warehouse floor area above the configured warehouse area, across a full 365-day rollout under both random and near-max-order policies.
- A deliberately overstocked scenario produces a nonzero overstock penalty and nonzero overstock units in the step's returned info.
- The random-policy sanity-check rollout shows the overstock penalty contributing a non-trivial (double-digit percentage, not near-zero and not near-total) share of total daily cost on at least several sampled days — logged and reviewed before Phase 3 begins.
- The environment's declared observation size matches the length of the vector it actually returns on every reset and step.

## Risks
- Overstock penalty invisible or dominant after reward scaling — Mitigation: step 7's sanity check is a hard gate before Phase 3; if the contribution is off, revisit the Phase 1 weight values before proceeding.
  - **Triggered and resolved this session**: a literal uniform-random policy over 365 days showed ~0% contribution at the original `WH_STORAGE_COST`-scale weight (order/transfer draws roughly balance under budget/transport caps, so the warehouse rarely accumulates past target buffer under pure noise). A "hoarding-biased" scripted rollout (order random full-range, transfer capped low, simulating an undertrained/over-ordering policy) is what actually exercises the term — at the original weight it capped at <2% of total daily cost even under heavy hoarding, confirming `procurement_cost` (hundreds of millions/day) dwarfs `WH_STORAGE_COST`-scale terms generally, not just the new one. Recalibrated `OVERSTOCK_WEIGHT = PURCHASE_COST * 0.005` in `config.py`; re-verified the same hoarding-biased rollout now averages ~15% contribution (range ~0.5%-49% across sampled days), and the literal uniform-random baseline still stays near 0% (expected — it rarely hoards). Re-ran all hard-invariant, boundary, compounding-scale, and responsiveness checks after recalibration; all pass.
- Area-scaling logic silently allows an edge case above the cap (e.g. rounding after floor) — Mitigation: dedicated hard-invariant test in this phase covering boundary orders that exactly hit or narrowly exceed the cap.
- New state feature breaks downstream code that assumes the old vector length — Mitigation: `pipeline.py` derives dims dynamically from `env.observation_space`, confirmed safe; the added assertion guards against future manual mismatches.

### Tests to Write
- Hard invariant: after any single `step()` call, and after a full 365-step rollout under both a random policy and a policy that always orders at the action-space maximum, occupied warehouse area never exceeds the configured warehouse area.
- Overstock responsiveness: a scenario that repeatedly orders well beyond each product's target buffer produces a strictly positive `overstock_penalty` and `overstock_units` in `info`, while a scenario that stays within the buffer produces zero (or near-zero) overstock penalty.
- Observation shape consistency: `len(env.reset())` and `len(env.step(...)[0])` both equal `env.observation_space.shape[0]` across multiple resets and steps.
- Boundary case: an order that would push occupied area to exactly the cap is accepted unscaled; an order that would push it one unit over is scaled down so the cap is not exceeded.
- Regression check: existing budget and transport-capacity scaling behavior (already-covered paths) still holds unchanged after the new area-scaling block is inserted.
- Compounding-scale check: an order sized to sit near both the per-product budget limit and the area limit simultaneously does not get floored down to zero units by the combined effect of the (now four) sequential scale-and-floor operations, when a nonzero order would still fit under either constraint alone.
