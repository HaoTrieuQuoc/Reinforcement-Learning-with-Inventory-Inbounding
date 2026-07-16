# Phase 1: Config Constants

Satisfies: FR-01, FR-03 groundwork (spec.md P1 stories on area-based capacity and overstock penalty; enables P1 target-buffer story).

## Requirements
`config.py` gains named, commented constants for product footprint, total warehouse area, per-product target-buffer multiplier, per-product overstock cost weight, average daily demand, and the warehouse replenishment-cycle window — all business-tunable values with no env logic attached yet, so they can be reviewed and unit-tested in isolation before any behavior changes.

## Steps
1. Add a per-product footprint array (m² per unit) using the resolved placeholder values from the spec, with a comment noting these are estimates pending real measurements.
2. Add a single total warehouse area value (m²) using the resolved spec value, with a comment explaining it is deliberately tighter than the old max-capacity footprint total.
3. Add a per-product buffer multiplier array (defaulting to the same value for all products per the spec) with a comment explaining it's meant to be tuned per product/location later.
4. Add a per-product overstock cost weight array, sized in the same order of magnitude as the existing warehouse storage cost values (not an arbitrary small number), with a comment explaining why the scale matters for the reward calculation.
5. Add an `AVG_DAILY_DEMAND` per-product array = `[5, 3, 1, 2, 6]`, with a comment that it mirrors `HolidayDemandGenerator.mean` in `env/advanced_demand_generator.py` (the default demand generator) and is a static approximation since the generator's true running mean isn't otherwise exposed.
6. Add a `REPLENISHMENT_CYCLE_DAYS` scalar (default 20), with a comment explicitly distinguishing it from `WH_TO_RETAIL_LEAD_TIME` (2 days, warehouse→retail transit only) — this new constant sizes how many days of demand the warehouse itself should buffer, per spec.md's Resolved Design Decisions sanity check (buffers ≈ current `WAREHOUSE_INITIAL` levels at the spec's chosen defaults).
7. Group the new constants under a clearly labeled section header consistent with the existing file's style (matching the existing `BUDGET CONSTRAINTS` / `TRANSPORT CAPACITY` section pattern).
8. Confirm every new per-product array has exactly one value per product and lines up positionally with the existing `PRODUCTS` list ordering.

## Success Criteria
- `config.py` imports cleanly with no errors.
- Each new constant has the same length as `NUM_PRODUCTS` (where applicable) and is documented with an inline comment explaining its purpose and source (estimate vs. tunable vs. derived-from-generator).
- The warehouse area value, footprint values, `AVG_DAILY_DEMAND`, and `REPLENISHMENT_CYCLE_DAYS` match the resolved spec numbers exactly.

## Risks
- Overstock weight chosen at the wrong order of magnitude — Mitigation: cross-check against `WH_STORAGE_COST` scale here, and re-verify with the live sanity check in Phase 2 before training.
  - **Resolved during Phase 2's mandatory sanity check**: `WH_STORAGE_COST`-scale weights contributed ~0.02% of total daily cost (invisible) because `procurement_cost` alone runs into the hundreds of millions/day and dwarfs even the existing storage-cost terms — not just the new overstock term. `OVERSTOCK_WEIGHT` was recalibrated to `PURCHASE_COST * 0.005` (≈40x-62x `WH_STORAGE_COST` per product), which produces a non-trivial (roughly double-digit percentage on active-overstock days, near-zero on well-behaved days) contribution without dominating. The "within a 10x band of `WH_STORAGE_COST`" test below is superseded by this finding — see Phase 2 for the actual verification.
- `REPLENISHMENT_CYCLE_DAYS` reused as `WH_TO_RETAIL_LEAD_TIME` by mistake — Mitigation: keep them as clearly separate, distinctly-named constants (do not alias one to the other).

### Tests to Write
- A config-loading test asserting each new per-product array (`FOOTPRINT_M2`, `BUFFER_MULTIPLIER`, `OVERSTOCK_WEIGHT`, `AVG_DAILY_DEMAND`) has length equal to `NUM_PRODUCTS`.
- A test asserting `WAREHOUSE_AREA_M2` and `REPLENISHMENT_CYCLE_DAYS` are positive scalars.
- ~~A test asserting the overstock weight values fall within the same rough order of magnitude as `WH_STORAGE_COST` (e.g. within a 10x band)~~ — superseded: Phase 2's live sanity check showed that band is too small to be visible against `procurement_cost`. Replaced by Phase 2's empirical contribution-percentage check (see phase-02 Success Criteria).
- A test computing `target_buffer_i` from the new constants and asserting each value is within, say, 2x of the corresponding `WAREHOUSE_INITIAL_i`, catching a magnitude mistake in `REPLENISHMENT_CYCLE_DAYS`/`BUFFER_MULTIPLIER` before it reaches Phase 2.
