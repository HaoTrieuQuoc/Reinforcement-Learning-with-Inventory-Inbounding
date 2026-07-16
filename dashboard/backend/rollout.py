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

_TARGET_BUFFER = (
    config.MIN_INVENTORY
    + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
)


def compute_allocated_m2() -> np.ndarray:
    """Per-product share of WAREHOUSE_AREA_M2.

    Same formula as ui/app.py's ALLOCATED_M2 (config.py's footprint-weighted
    target-buffer split), recomputed locally rather than imported — per
    FR-08's isolation intent (no shared code between the two dashboards).
    """
    buffer_area_weight = _TARGET_BUFFER * config.FOOTPRINT_M2
    return config.WAREHOUSE_AREA_M2 * buffer_area_weight / np.sum(buffer_area_weight)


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
        wh_area_occupied_m2: float, total
        wh_area_occupied_per_product_m2: list[float], per product
        overstock_units_per_product: list[float], per product
        overstock_units_total: float (sum of the above)
        overstock_units_total_env: float (info["overstock_units"], for
            cross-checking overstock_units_total against the env's own
            aggregate)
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
        area_per_product = warehouse_inventory * config.FOOTPRINT_M2
        daily_cost = float(info["total_cost"])
        cumulative_cost += daily_cost

        records.append({
            "day": len(records) + 1,
            "warehouse_inventory": warehouse_inventory.tolist(),
            "wh_area_occupied_m2": float(info["wh_area_occupied_m2"]),
            "wh_area_occupied_per_product_m2": area_per_product.tolist(),
            "overstock_units_per_product": overstock_per_product.tolist(),
            "overstock_units_total": float(np.sum(overstock_per_product)),
            "overstock_units_total_env": float(info["overstock_units"]),
            "daily_cost": daily_cost,
            "cumulative_cost": cumulative_cost,
            "stockout": int(info["stockout"]),
        })

    return records
