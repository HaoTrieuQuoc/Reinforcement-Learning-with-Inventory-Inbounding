"""Phase 4 tests: UI data/computation logic (ui/app.py), without importing
Streamlit rendering code. Formulas are replicated here to mirror
ui/app.py's ALLOCATED_M2 and run_sim() implementations exactly."""

import os

import numpy as np
import pytest
import torch

import config
from env.multi_echelon_env import MultiEchelonEnv
from agent.sac_alphalr import SACAlphaLR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor.pth")


def _allocated_m2():
    """Mirrors the ALLOCATED_M2 computation in ui/app.py."""
    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
    )
    buffer_area_weight = target_buffer * config.FOOTPRINT_M2
    return config.WAREHOUSE_AREA_M2 * buffer_area_weight / np.sum(buffer_area_weight)


def _load_agent(env):
    sd = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    ma = env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, "cpu")
    if os.path.exists(ACTOR_PATH):
        agent.actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
        agent.actor.eval()
    return agent


def _run_sim(days):
    """Mirrors ui/app.py's run_sim() core loop."""
    env = MultiEchelonEnv()
    agent = _load_agent(env)
    s = env.reset()
    recs = []
    done = False
    while not done and len(recs) < days:
        a = agent.select_action(s, deterministic=True)
        ns, r, done, info = env.step(a)
        recs.append({
            "day": len(recs) + 1,
            "total_cost": int(info["total_cost"]),
            "wh_inv_per_product": env.warehouse_inventory.copy(),
            "wh_area_occupied_m2": float(info.get("wh_area_occupied_m2", 0)),
        })
        s = ns
    return recs


# ---------------------------------------------------------------------------
# 12. Per-product occupied m2 sums to info["wh_area_occupied_m2"]
# ---------------------------------------------------------------------------

def test_per_product_occupied_area_matches_info_total():
    recs = _run_sim(10)
    assert len(recs) == 10

    sample_day = recs[len(recs) // 2]
    per_product_area = sample_day["wh_inv_per_product"] * config.FOOTPRINT_M2
    total_from_per_product = float(np.sum(per_product_area))

    assert total_from_per_product == pytest.approx(
        sample_day["wh_area_occupied_m2"], abs=1e-3
    )


# ---------------------------------------------------------------------------
# 13. ALLOCATED_M2 sums to WAREHOUSE_AREA_M2
# ---------------------------------------------------------------------------

def test_allocated_m2_sums_to_warehouse_area():
    allocated = _allocated_m2()
    assert len(allocated) == config.NUM_PRODUCTS
    assert np.all(allocated > 0)
    assert np.sum(allocated) == pytest.approx(config.WAREHOUSE_AREA_M2, abs=1e-4)


# ---------------------------------------------------------------------------
# 14. Smoke test: run_sim core loop completes without error for various day counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("days", [7, 30, 365])
def test_run_sim_smoke(days):
    recs = _run_sim(days)
    assert len(recs) == days
    for r in recs:
        assert "wh_inv_per_product" in r
        assert len(r["wh_inv_per_product"]) == config.NUM_PRODUCTS
        assert r["wh_area_occupied_m2"] >= 0
