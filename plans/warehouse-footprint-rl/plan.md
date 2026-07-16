# Plan: Physical Footprint & Overstock-Aware Inventory RL
Status: ✅ Complete
Date: 2026-07-16
Mode: Hard

## Overview
Replace the unit-count warehouse capacity constraint in `MultiEchelonEnv` with an area-based (m²) constraint, add an explicit `overstock_penalty` to the reward, retrain the SAC-AlphaLR agent from scratch, and update the Streamlit UI to show per-product m² fill — so the agent's ordering decisions reflect real physical shelf-space trade-offs instead of treating all products as equally "large."

## Phases
- [x] Phase 1: Config constants — add `FOOTPRINT_M2`, `WAREHOUSE_AREA_M2`, `BUFFER_MULTIPLIER`, `OVERSTOCK_WEIGHT` to `config.py`
- [x] Phase 2: Env logic — area-based capacity scaling, overstock penalty, state vector update, reward-magnitude sanity check
- [x] Phase 3: Retrain SAC-AlphaLR from scratch and compare against baseline metrics
- [x] Phase 4: Streamlit UI — per-product occupied/total m² panel

## Research Summary
Two parallel researcher agents reviewed the spec against the current codebase and endorsed the approach as specified, with four implementation-level findings baked into this plan:

1. **Area constraint placement**: `env/multi_echelon_env.py` `step()` already has three "compute usage → if exceeds cap, scale by ratio, floor" blocks (daily budget, per-product budget, transport capacity, lines ~140-167). The area constraint should be a 4th block of the same shape, inserted after the transport-capacity floor and before `self.warehouse_inventory += order_to_wh` (~line 178).
2. **Reward scale risk (critical)**: `REWARD_SCALE = 1e-8` and existing cost terms are ~1e9-1e10 VND. `OVERSTOCK_WEIGHT` must be sized in the same VND-per-unit order of magnitude as `WH_STORAGE_COST` (~1000-3000/unit), not an arbitrary small number, or it will vanish or dominate the reward. Phase 2 includes an explicit sanity-check step (log the penalty's contribution to `total_cost_value` over random-policy rollout days) that must be done *before* Phase 3 training starts.
3. **state_dim sync risk**: `state_dim` in `__init__` (`num_prods*12 + 3`) is a hand-maintained constant separate from the actual `_get_state()` concatenation. Any new state feature (e.g. area-normalized inventory) must be reflected in both, with an assertion added to catch future drift. Downstream callers (`train.py`'s unused `InventoryEnv` path aside, `pipeline.py`) derive dims dynamically from `env.observation_space`, so no other hardcoded dims exist elsewhere.
4. **Checkpoint incompatibility is expected, not a bug**: `pipeline.py` loads `outputs/actor.pth` with `strict=True`. Any observation-shape change breaks the old checkpoint (`RuntimeError: size mismatch`). Full retraining from scratch (Phase 3) is required and is already called out as acceptable in the spec's Assumptions.

Chosen approach: implement exactly as specified in `plans/warehouse-footprint-rl/spec.md`, no deviations. Phase ordering follows the dependency chain: config → env logic (+ sanity check) → retrain → UI, since UI and training both depend on the env's new shapes being finalized first.

## Red-Team Findings Applied
`plan-reviewer` (verdict: WARN, 3 ACCEPTED HIGH + 1 ACCEPTED MEDIUM) found gaps not caught by the researchers; all four are now fixed in spec.md and the phase files:
1. **Missing `avg_daily_demand_i` constant** — FR-03's formula referenced a value that didn't exist anywhere in config. Fixed: added `AVG_DAILY_DEMAND = [5, 3, 1, 2, 6]` to Phase 1, sourced from `HolidayDemandGenerator.mean`.
2. **Ambiguous inventory pool in the overstock formula** — reusing retail's `MIN_INVENTORY` + the 2-day `WH_TO_RETAIL_LEAD_TIME` against `warehouse_inventory` would have made nearly all warehouse stock register as "overstock" always (target buffers ~10-50 units vs. `WAREHOUSE_INITIAL` in the hundreds). Fixed: overstock_penalty explicitly targets `warehouse_inventory`; a new `REPLENISHMENT_CYCLE_DAYS=20` constant (distinct from the transit-only lead time) replaces the lead-time term, producing buffers that track `WAREHOUSE_INITIAL` closely (verified in spec.md).
3. **Old unit-count clamp not scheduled for removal** — `np.minimum(self.warehouse_inventory, WAREHOUSE_CAPACITY)` (post-add hard truncation) would have coexisted with the new pre-add area scale-down, double-enforcing two contradictory capacity notions. Fixed: Phase 2 step 1b explicitly removes it.
4. **Hardcoded "152 triệu VND/ngày · 0% stockout" UI text** would go stale after Phase 3 retraining and misrepresent the new agent. Fixed: Phase 4 step 4b computes it from `outputs/eval_results.json` instead.

A fifth (NOTED, non-blocking) finding — compounding quantization loss across four sequential scale-and-floor operations — is addressed with an added test in Phase 2 rather than a design change.

## Dependencies
- Phase 2 depends on Phase 1 (config constants must exist before env logic references them).
- Phase 3 depends on Phase 2 being complete and passing its tests (training on a broken env wastes compute).
- Phase 4 depends on Phase 2 (needs the new `info`/state fields to render) but not on Phase 3 (UI can be built/tested against a freshly-initialized env before training finishes, though final UI verification should use the retrained checkpoint).
- No external services. No blocked work.

## Risks
- HIGH: Overstock penalty magnitude miscalibrated relative to `REWARD_SCALE`, causing the term to be invisible or to dominate training — Mitigation: Phase 2 includes a mandatory pre-training sanity-check step logging penalty contribution vs. total cost; Phase 3 will not start until that check passes.
- HIGH: `outputs/actor.pth` becomes incompatible with the new observation shape — Mitigation: expected and accepted per spec; Phase 3 retrains from scratch and old checkpoint is treated as disposable (optionally archived, not preserved as the live checkpoint).
- MEDIUM: `state_dim` hardcoded formula drifts out of sync with `_get_state()`'s actual output length — Mitigation: Phase 2 adds an assertion in `__init__`/`reset()` that the two agree.
- MEDIUM: "No large regression" success criterion in the spec is vague — Mitigation: Phase 3 defines a concrete threshold (total cost within ±15% of baseline `outputs/eval_results.json`, stockout rate at or below baseline).
- LOW: UI rendering per-product floor-plan bars adds noticeable latency for 365-day runs — Mitigation: Phase 4 computes per-product m² from already-collected per-day info records (no extra env calls), verified against the NFR's "same order of magnitude" bar.

## Session Notes
<!-- Updated by cook automatically — do not edit manually -->

**Last active:** 2026-07-16 (cook session)
**Phase in progress:** none — all 4 phases implemented and re-verified against the final checkpoint; ready for Step 4 (`code-reviewer`)
**Status:** Phase 1-4 complete; tester gate passed (24 pass, 1 accepted xfail); moving to code-reviewer

### Decisions made this session
- Phase 1 config values match spec.md exactly: FOOTPRINT_M2 = [0.020, 0.035, 0.060, 0.010, 0.008], WAREHOUSE_AREA_M2 = 40.0, BUFFER_MULTIPLIER = [1.5]*5, AVG_DAILY_DEMAND = [5, 3, 1, 2, 6], REPLENISHMENT_CYCLE_DAYS = 20.
- Phase 2 implemented: area-based scale-down as a 4th scale-and-floor block in `step()`; removed the old unit-count clamp; state_dim synced (`num_prods*12+3` → `+4`) with length-consistency assertions.
- **OVERSTOCK_WEIGHT tuning history**: started at `WH_STORAGE_COST`-scale (invisible, ~0.02% of cost) → `PURCHASE_COST * 0.005` (still exploitable, see below) → **final: `PURCHASE_COST * 0.02`**, cutting the "hold vs. reorder" payback period to 50 days for every product.
- **Retrain #1 (200 ep, weight=0.005)**: hoarded AirPods to 978 units vs. a 210-unit target buffer — a genuine reward exploit, not an env bug (all Phase 2 tests passed). Archived to `outputs/archive_hoarding_exploit_v1/`.
- **Retrain #2 (200 ep, weight=0.02)**: hoarding fixed (overstock 0.0164 vs. random 0.288/day, ~17.6x lower) but undertrained — cost regressed +107% (315.0M vs. 152.1M baseline) with erratic per-episode costs never stabilizing. User chose "train longer" over accepting the regression. Archived to `outputs/archive_undertrained_v2/`.
- **Retrain #3 (450 ep, weight=0.02, FINAL / live checkpoint)**: 1683.8s wall time, best cost 33.48B VND. This is the checkpoint code-reviewer and the UI now use.
  - Total cost: **156.1M VND/day vs. 152.1M baseline → +2.6%**, well inside the ±15% band.
  - Stockout: **0.00% vs. 0.00% baseline** — matches exactly.
  - **Hard-fail criterion 1 (area invariant)**: max occupied 11.25/40.0 m² across all 365 days. Never violated. PASS.
  - **Hard-fail criterion 2 (overstock vs. random baseline)**: trained agent 3.40 units/day vs. 5-seed random-policy average 1.95 units/day — **FAILS** the strict "trained < random" comparison, but the mechanism is different from Retrain #1's exploit: per-product breakdown shows the overstock now comes entirely from MacBook, in periodic batch-order bursts (avg inventory 15.68 vs. 38-unit buffer, final inventory 0, no permanent accumulation) rather than AirPods-style permanent hoarding. Diagnosed as the agent learning a legitimate order-up-to batching policy for MacBook (highest per-unit cost/footprint/transport cost) that periodically exceeds a static buffer threshold, not a reward exploit.
  - **User decision**: presented both interpretations and the cost/stockout improvement; user chose to **accept as a known limitation** rather than retune further. `tests/test_trained_agent.py::test_trained_agent_overstock_lower_than_random_policy` marked `xfail(strict=True)` with the reasoning above, so the suite reports this honestly (24 passed, 1 xfailed) instead of a silent green or a blocking red.
  - Verification script + raw numbers saved to `outputs/phase3_hard_invariant_check.json`.
- **Phase 4 complete**: `ui/app.py` now captures per-product `warehouse_inventory` each simulated day (`env.warehouse_inventory.copy()` after `step()` — negligible overhead, measured 0.06s added for a full 365-day rollout). New "🏗️ Diện tích kho theo từng sản phẩm" panel shows occupied vs. allocated m² for all 5 products (iPhone/iPad/MacBook/Apple Watch/AirPods), matching the env's own `wh_area_occupied_m2` (spot-checked: `sum(occupied_m2) == info["wh_area_occupied_m2"]` to float precision). `ALLOCATED_M2` per product is a business-meaningful partition of `WAREHOUSE_AREA_M2` proportional to each product's footprint-weighted target buffer, and sums exactly to `WAREHOUSE_AREA_M2` (verified: 40.000004 vs 40.0, float rounding only).
  - Sidebar "Model Status" line reads `avg_daily_cost`/`avg_stockout` live from `outputs/eval_results.json`.
  - Removed the old `WAREHOUSE_CAPACITY` import and unit-count text from the welcome screen; replaced with area-based "Diện tích: 40 m²". Retail-side unit-count text is untouched (out of this phase's scope).
  - `python3 -m py_compile ui/app.py` passes.

### Next immediate action
Proceed to Step 4 of the `--hard` pipeline: spawn `code-reviewer` (mandatory, no auto-approve). After approval, Step 5: `project-manager`, `docs-manager`, then `git-manager` (ask before pushing).
