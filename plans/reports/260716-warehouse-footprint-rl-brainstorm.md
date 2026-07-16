# Brainstorm: Physical Footprint & Overstock-Aware Inventory RL

**Date:** 2026-07-16

## Context Scouted

- `env/multi_echelon_env.py`: 2-echelon supply chain (Distributor → Central Warehouse → Retail → Customer), 5 products (iPhone, iPad, MacBook, Apple Watch, AirPods).
- `WAREHOUSE_CAPACITY` in `config.py`/`multi_echelon_env.py` is a **unit count** per product (e.g. `[500, 400, 200, 300, 800]`), not a physical floor area. There is no m²/footprint concept anywhere in the codebase.
- Reward = `-(purchase_cost + storage_cost + transport_cost + shortage_penalty)`. There is no explicit "overstock" term — excess inventory is only discouraged indirectly through per-day storage cost.
- `agent/sac_alphalr.py` is a standard SAC (Soft Actor-Critic) implementation with an auto-tuned entropy coefficient (`log_alpha`) — the "AlphaLR" part refers to the learned/adaptive alpha (temperature), not a different core algorithm.
- `ui/app.py` (Streamlit) already visualizes average warehouse/retail fill level as a single aggregate progress bar; it does not break down capacity or fill level per product, and has no floor-plan or spatial visualization.
- Demand comes from `HolidayDemandGenerator` (synthetic, seasonal) — there is no real historical sales/warehouse data in the project.

## Ideas Explored

1. **Keep unit-count capacity, only prettify UI** — rejected. Doesn't address the user's actual complaint that different products (MacBook vs. AirPods) shouldn't occupy warehouse space equally.
2. **Add m² footprint per product as a real constraint on warehouse capacity** — accepted. Matches the real logistics problem: warehouse capacity is bounded by floor/shelf area, not arbitrary unit counts.
3. **Add explicit overstock penalty distinct from storage cost** — accepted. Storage cost alone is a weak, indirect signal; a dedicated penalty term against a target buffer level makes "avoid overstock" a first-class part of the reward instead of an emergent side-effect.
4. **Real-time animated "game" warehouse UI (drag-drop, isometric, moving crates)** — explored, deferred. Streamlit has no native animation/canvas loop; this requires a custom Streamlit component (separate HTML/JS/CSS work), which is a distinct engineering effort from the RL/env changes. User agreed to defer this to a follow-up spec once the core RL change (footprint + overstock penalty) is working.
5. **Wait for real warehouse/demand data before modeling footprint** — explored, rejected for now. User chose to proceed with reasonable estimated m² values (clearly flagged as assumptions), since blocking on real data would stall progress indefinitely.

## User's Direction

- Model warehouse capacity by **physical footprint (m²) per product**, not raw unit count — this changes the environment's capacity constraint, observation space, and action space semantics.
- Add an **explicit overstock penalty** term to the reward, separate from the existing storage cost, penalizing inventory above a target buffer level per product.
- UI: static, day-by-day updated **warehouse floor-plan visualization** (grid/shelf view per product, area-based fill) for this iteration — MVP first.
- A fully animated, "game-like" interactive warehouse (custom Streamlit component, drag-drop, real-time motion) is a **separate future spec**, scoped after the RL core lands.
- No real-world data available yet — proceed with clearly-labeled estimated footprint/demand values rather than blocking on data collection.

## Open Questions

- Exact m² footprint per product (iPhone/iPad/MacBook/Apple Watch/AirPods box or pallet footprint) — using estimated placeholder values, to be swapped for real measurements later.
- Target inventory buffer level per product that defines "overstock" (fixed target vs. formula-based, e.g. safety-stock style) — needs a concrete rule before implementation.
- Whether the model should retrain from scratch or fine-tune from the existing `outputs/actor.pth` checkpoint once the observation/action space changes shape (they will, since footprint changes what "capacity" means).

## Risks

1. **Changing capacity semantics changes the observation/action space shape** — the existing trained checkpoint (`outputs/actor.pth`) will very likely be incompatible and require full retraining, not fine-tuning.
2. **Poorly chosen overstock penalty weight** can destabilize training (SAC is sensitive to reward scale) — needs careful tuning alongside the existing `REWARD_SCALE` and `SHORTAGE_PENALTY` magnitudes.
3. **Estimated footprint values may not reflect reality** — decisions/visuals built on them are illustrative, not production-accurate, until real warehouse measurements are available.
