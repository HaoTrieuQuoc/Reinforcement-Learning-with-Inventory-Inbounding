# Phase 4: UI — Per-Product Warehouse Footprint Panel

Satisfies: FR-06 (spec.md P1 story — viewer of the Streamlit dashboard sees warehouse fill broken down per product in m² and % of allocated area). Explicitly excludes the P3 out-of-scope story (animated/game-like canvas UI).

## Requirements
The Streamlit dashboard shows, for the selected simulation run, a per-product breakdown of occupied m² versus allocated m² for all five products — replacing or supplementing the current single aggregate warehouse fill bar — using a static floor-plan/bar style consistent with the rest of the dashboard's visual language, with no added simulation latency.

## Steps
1. Extend the simulation run helper to capture per-product warehouse inventory (not just the aggregate average) for each simulated day, since the current recorded metrics only track an aggregate warehouse inventory level.
2. Compute each product's occupied m² (inventory times its footprint) and its share of the total allocated warehouse area for the currently selected day (or an averaged view across the run, consistent with how the rest of the dashboard already summarizes multi-day runs).
3. Add a new panel to the warehouse section of the dashboard showing all five products side by side, each with its occupied vs. allocated m² and a visual fill indicator, styled consistently with the existing card/meter components already used elsewhere on the page.
4. Update the existing aggregate warehouse fill display and any hardcoded old unit-count capacity labels so they no longer describe the retired unit-count capacity, replacing them with area-based figures.
4b. Replace the hardcoded "Model Status" line (`ui/app.py`, currently a static string like "152 triệu VND/ngày · 0% stockout") with values computed dynamically from the retrained agent's `outputs/eval_results.json`, since Phase 3's retraining will change these numbers and the old hardcoded text would otherwise silently misrepresent the new agent's actual performance.
5. Verify the panel's numbers match the environment's own reported values for the same day by spot-checking a few days against the underlying step info/state.
6. Confirm the new panel does not noticeably slow down a full 365-day simulation run compared to before the change.

## Success Criteria
- The dashboard displays occupied and total allocated m² for all five products on every simulated day of a run, not just an aggregate figure.
- Numbers shown in the panel match the environment's underlying per-product inventory and configured footprint values for the same day, spot-checked and confirmed correct.
- A 365-day simulation run through the dashboard completes in the same order of magnitude of time as before this change.
- No leftover UI text still references the old raw unit-count warehouse capacity values.

## Risks
- Per-day per-product data significantly increases the size of data passed to the UI layer, adding latency — Mitigation: verify against the NFR's "same order of magnitude" bar in step 6; if needed, compute the per-product breakdown only for the currently selected day rather than storing it for every day.
- UI panel becomes visually cluttered with five products at once — Mitigation: reuse the existing compact card/badge styling already established for the five products elsewhere in the dashboard for visual consistency.

### Tests to Write
- A test (or scripted check) confirming the per-product occupied m² values computed for display equal `inventory_i * FOOTPRINT_M2_i` for each product on a sampled day, matching values pulled directly from the environment.
- A test confirming the sum of all products' allocated m² shown in the panel equals the configured total warehouse area.
- A smoke test that a full run through the updated dashboard code path (run function, not necessarily the Streamlit rendering itself) completes without error for a range of simulated day counts (e.g. 7, 30, 365).
- A manual/visual check that no stale unit-count capacity text (e.g. old "500/400/200/300/800" style labels) remains anywhere in the dashboard.
