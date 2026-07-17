"""Self-contained rollout wrapper for the 3D dashboard backend.

Independent of ui/app.py and pipeline.py by design (see plan.md Research
Summary item 3) — this repo already has two independent copies of similar
rollout logic, this is a third.

Does not modify env/, agent/, or config.py.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import config
from env.multi_echelon_env import MultiEchelonEnv
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.sac_alphalr import SACAlphaLR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor.pth")

PRODUCT_LABELS = ["iPhone", "iPad", "MacBook", "Apple Watch", "AirPods"]

DEFAULT_SEED = 42

# Which products appear on each physical rack in the dashboard's 3D view.
# Purely a rendering grouping (config.NUM_RACKS_VISUAL / RACK_CAPACITY_CARTONS)
# — the env has no notion of per-rack capacity, only a total carton budget.
# All 3 racks carry all 5 products side by side (not one rack per product):
# a real warehouse rack holds a mix of goods, not a single SKU, so each
# product's pallets are split evenly across all NUM_RACKS_VISUAL racks
# (see main.js's buildRoom/syncRackPallets, which divides each product's
# count by len(RACK_GROUPS) accordingly) instead of being confined to one
# dedicated rack.
RACK_GROUPS = [
    {"rack": i, "label": label, "product_indices": list(range(config.NUM_PRODUCTS))}
    for i, label in enumerate(["Rack A", "Rack B", "Rack C"][:config.NUM_RACKS_VISUAL])
]

# Static holiday/event windows the demand generator applies a multiplier
# around (env/advanced_demand_generator.py's HolidayDemandGenerator.holidays)
# — not derived from the seeded rollout itself, just the fixed calendar the
# generator always uses. Exposed so the frontend can mark these days on the
# scrub bar without duplicating the day/width table by hand.
HOLIDAYS = [
    {"day": day, "name": info["name"], "width": info["width"]}
    for day, info in HolidayDemandGenerator().holidays.items()
]

_TARGET_BUFFER = (
    config.MIN_INVENTORY
    + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
)


def compute_allocated_cartons() -> np.ndarray:
    """Per-product share of TOTAL_WAREHOUSE_CARTONS.

    Reads config.PER_PRODUCT_CARTON_CAP directly rather than recomputing the
    split locally: that constant is now the actual hard cap
    env/multi_echelon_env.py enforces per product (see its comment for why
    an aggregate-only cap let one product monopolize the whole warehouse),
    so the dashboard must show the same numbers the agent is bound by.
    """
    return config.PER_PRODUCT_CARTON_CAP


def compute_overstock_per_product(warehouse_inventory: np.ndarray) -> np.ndarray:
    """Per-product overstock units for a given warehouse inventory snapshot.

    Mirrors env/multi_echelon_env.py step()'s internal formula (lines
    230-237): target_buffer = MIN_INVENTORY + BUFFER_MULTIPLIER *
    AVG_DAILY_DEMAND * REPLENISHMENT_CYCLE_DAYS, then
    max(warehouse_inventory - target_buffer, 0) per product. The env only
    exposes np.sum() of this in info["overstock_units"], not the per-product
    breakdown the dashboard's P2 story (rack color) needs.
    """
    return np.maximum(np.asarray(warehouse_inventory) - _TARGET_BUFFER, 0)


def load_actor():
    """Load the trained checkpoint. Raises FileNotFoundError if missing."""
    if not os.path.exists(ACTOR_PATH):
        raise FileNotFoundError(
            f"Trained checkpoint not found at {ACTOR_PATH}. "
            "Run pipeline.py to train/produce outputs/actor.pth first."
        )

    env = MultiEchelonEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = env.action_space.high
    agent = SACAlphaLR(state_dim, action_dim, max_action, "cpu")
    agent.actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
    agent.actor.eval()
    return agent


def run_rollout(seed: int = DEFAULT_SEED) -> list[dict]:
    """Run one full deterministic 365-day rollout and return per-day records.

    Seeded (policy is already deterministic via agent.select_action(...,
    deterministic=True); the demand generator is NOT seeded by default in
    MultiEchelonEnv, so it must be seeded explicitly here for the whole
    rollout to be reproducible run to run) — see plan.md Research Summary
    item 5.

    Each record is a dict with keys:
        day: int (1-indexed, 1..config.EPISODE_LENGTH)
        warehouse_inventory: list[float], per product
        wh_cartons_occupied: float, total
        wh_cartons_occupied_per_product: list[float], per product
        overstock_units_per_product: list[float], per product
        overstock_units_total: float (sum of the above)
        overstock_units_total_env: float (info["overstock_units"], for
            cross-checking overstock_units_total against the env's own
            aggregate)
        fill_efficiency_score_per_product: list[float], per product
        daily_cost: float (info["total_cost"])
        cumulative_cost: float (running sum of daily_cost)
        stockout: int (info["stockout"])
    """
    agent = load_actor()
    env = MultiEchelonEnv(demand_generator=HolidayDemandGenerator(seed=seed))

    state = env.reset()
    records = []
    cumulative_cost = 0.0
    done = False
    while not done:
        action = agent.select_action(state, deterministic=True)
        state, _, done, info = env.step(action)

        warehouse_inventory = env.warehouse_inventory.copy()
        overstock_per_product = compute_overstock_per_product(warehouse_inventory)
        cartons_per_product = warehouse_inventory / config.UNITS_PER_CARTON
        daily_cost = float(info["total_cost"])
        cumulative_cost += daily_cost

        records.append({
            "day": len(records) + 1,
            "warehouse_inventory": warehouse_inventory.tolist(),
            "wh_cartons_occupied": float(info["wh_cartons_occupied"]),
            "wh_cartons_occupied_per_product": cartons_per_product.tolist(),
            "overstock_units_per_product": overstock_per_product.tolist(),
            "overstock_units_total": float(np.sum(overstock_per_product)),
            "overstock_units_total_env": float(info["overstock_units"]),
            "fill_efficiency_score_per_product": np.asarray(
                info["fill_efficiency_score"]
            ).tolist(),
            "daily_cost": daily_cost,
            "cumulative_cost": cumulative_cost,
            "stockout": int(info["stockout"]),
        })

    return records
