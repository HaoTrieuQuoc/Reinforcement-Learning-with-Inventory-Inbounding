"""Self-contained rollout wrapper for the 3D dashboard backend.

Tách biệt với giao diện Streamlit và pipeline huấn luyện để backend có thể
khởi động độc lập, tải checkpoint một lần và phát dữ liệu qua WebSocket.

Mirrors the weekly/m² retail model ui/app.py already runs
(env/weekly_retail_env.py's WeeklyRetailEnv) and its 4-algorithm comparison
(Random baseline, Q-learning, SARSA, SAC-AlphaLR), instead of the old
daily/carton MultiEchelonEnv model.

Does not modify env/, agent/, or config.py.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import config
from env.weekly_retail_env import WeeklyRetailEnv, RETAIL_FOOTPRINT_M2, RETAIL_STORE_AREA_M2
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent
from agent.sac_alphalr import SACAlphaLR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor.pth")

PRODUCT_LABELS = ["iPhone", "iPad", "MacBook", "Apple Watch", "AirPods"]

# Algorithm keys the dashboard can stream, in comparison order — mirrors
# ui/app.py's results dict order (Random -> Q-learning -> SARSA -> SAC).
ALGORITHMS = [
    {"key": "random", "label": "Ngẫu nhiên"},
    {"key": "q_learning", "label": "Q-learning"},
    {"key": "sarsa", "label": "SARSA"},
    {"key": "sac", "label": "SAC-AlphaLR"},
]
ALGORITHM_KEYS = [a["key"] for a in ALGORITHMS]

DEFAULT_SEED = 42
TRAIN_EPISODES = 200

# EPISODE_LENGTH (365 days) isn't a multiple of PLAN_DAYS (7), so an
# unbounded "while not done" loop would run a 53rd, 1-day partial week.
# ui/app.py avoids that by hard-capping at 52 weeks; matched here so the
# dashboard and Streamlit report the same rollout for a given algo/seed.
NUM_WEEKS = 52

# Static holiday/event windows, converted from the demand generator's
# day-based calendar (env/advanced_demand_generator.py's
# HolidayDemandGenerator.holidays) to week-based, since the dashboard now
# scrubs through weeks (0-51) instead of days (0-364).
HOLIDAYS = [
    {
        "week": day // 7,
        "name": info["name"],
        "width_weeks": max(1, info["width"] // 7),
    }
    for day, info in HolidayDemandGenerator().holidays.items()
]

# Each product's *fair-share* floor budget: how much of RETAIL_STORE_AREA_M2
# it "should" occupy given its normal weekly demand. This is the
# denominator the dashboard's fill-ratio bar and overstock coloring use —
# the m²-based analogue of the old carton model's PER_PRODUCT_CARTON_CAP.
_WEEKLY_DEMAND_M2 = np.array(config.BUSINESS_CONFIG["normal_daily_demand"], dtype=np.float32) * 7 * RETAIL_FOOTPRINT_M2


def compute_allocated_m2() -> np.ndarray:
    return (RETAIL_STORE_AREA_M2 * _WEEKLY_DEMAND_M2 / np.sum(_WEEKLY_DEMAND_M2)).astype(np.float32)


def build_holidays(holiday_scale: float = 1.0) -> dict:
    """Return a dashboard-only holiday scenario without mutating config."""
    holidays = {}
    for day, values in config.BUSINESS_CONFIG["holidays"].items():
        peak = np.asarray(values["peak_per_product"], dtype=np.float32)
        scaled_peak = 1.0 + (peak - 1.0) * holiday_scale
        holidays[day] = {
            "name": values["name"],
            "width": values["width"],
            "peak_per_product": scaled_peak,
        }
    return holidays


def _make_env(
    seed: int,
    demand: np.ndarray | None = None,
    holiday_scale: float = 1.0,
) -> WeeklyRetailEnv:
    generator = HolidayDemandGenerator(
        mean=demand,
        holidays=build_holidays(holiday_scale),
        seed=seed,
    )
    return WeeklyRetailEnv(demand_generator=generator)


def _rollout_with_policy(env, act_fn) -> list[dict]:
    """Run one full episode (<=52 weeks) with act_fn(state) -> order_qty,
    returning per-week records in the shape the WebSocket streams."""
    state = env.reset()
    records = []
    cumulative_cost = 0.0
    done = False
    while not done and len(records) < NUM_WEEKS:
        action = act_fn(state)
        state, _, done, info = env.step(action)
        cumulative_cost += float(info["total_cost"])

        records.append({
            "week": len(records) + 1,
            "order_qty": np.asarray(info["order_qty"]).tolist(),
            "inventory_after": np.asarray(info["inventory_after"]).tolist(),
            "inventory_footprint": np.asarray(info["inventory_footprint"]).tolist(),
            "retail_m2_after_order": float(info["retail_m2_after_order"]),
            "retail_m2_capacity": float(info["retail_m2_capacity"]),
            "retail_m2_pct": float(info["retail_m2_pct"]),
            "procurement": float(info["procurement"]),
            "storage": float(info["storage"]),
            "shortage": float(info["shortage"]),
            "revenue": float(info["revenue"]),
            "sold_units": int(info["sold_units"]),
            "total_cost": float(info["total_cost"]),
            "cumulative_cost": cumulative_cost,
            "stockout_units": int(info["stockout_units"]),
        })

    return records


def _load_sac_actor():
    """Load the WeeklyRetailEnv-compatible trained checkpoint."""
    if not os.path.exists(ACTOR_PATH):
        raise FileNotFoundError(
            f"Trained checkpoint not found at {ACTOR_PATH}. "
            "Provide an SAC actor trained for WeeklyRetailEnv (state=26, action=5)."
        )

    state_dim = len(_make_env(DEFAULT_SEED).reset())
    agent = SACAlphaLR(state_dim, config.NUM_PRODUCTS, config.MAX_ORDER, "cpu")
    state_dict = torch.load(ACTOR_PATH, map_location="cpu")
    fc1_weight = state_dict.get("fc1.weight")
    mean_weight = state_dict.get("mean.weight")
    if (
        fc1_weight is None
        or mean_weight is None
        or fc1_weight.shape[1] != state_dim
        or mean_weight.shape[0] != config.NUM_PRODUCTS
    ):
        raise ValueError(
            "outputs/actor.pth is incompatible with WeeklyRetailEnv; "
            f"expected state={state_dim}, action={config.NUM_PRODUCTS}."
        )
    agent.actor.load_state_dict(state_dict)
    agent.actor.eval()
    return agent


def run_rollout(
    algo: str,
    seed: int = DEFAULT_SEED,
    demand: list[float] | np.ndarray | None = None,
    holiday_scale: float = 1.0,
) -> list[dict]:
    """Run one full deterministic rollout (<=52 weeks) for the given
    algorithm and return per-week records.

    Seeded so every connection/reconnect (and every process restart)
    replays the same rollout for a given algo — np.random.seed() covers
    both the random baseline's own draws and Q-learning/SARSA's
    epsilon-greedy exploration during training.
    """
    if algo not in ALGORITHM_KEYS:
        raise ValueError(f"Unknown algorithm {algo!r}; expected one of {ALGORITHM_KEYS}")

    demand_array = None if demand is None else np.asarray(demand, dtype=np.float32)
    if demand_array is not None and demand_array.shape != (config.NUM_PRODUCTS,):
        raise ValueError(f"demand must contain {config.NUM_PRODUCTS} values")
    if demand_array is not None and np.any((demand_array < 1) | (demand_array > 200)):
        raise ValueError("demand values must be between 1 and 200")
    if not 0.5 <= holiday_scale <= 5.0:
        raise ValueError("holiday_scale must be between 0.5 and 5.0")

    if algo == "random":
        np.random.seed(seed)
        env = _make_env(seed, demand_array, holiday_scale)
        return _rollout_with_policy(env, lambda state: np.random.uniform(0, config.MAX_ORDER))

    if algo in ("q_learning", "sarsa"):
        np.random.seed(seed)
        agent = QLearningAgent() if algo == "q_learning" else SARSAAgent()
        agent.train_episode(_make_env(seed, demand_array, holiday_scale), episodes=TRAIN_EPISODES)
        env = _make_env(seed, demand_array, holiday_scale)
        return _rollout_with_policy(env, lambda state: agent.act(state, train=False))

    agent = _load_sac_actor()
    env = _make_env(seed, demand_array, holiday_scale)
    return _rollout_with_policy(env, lambda state: agent.select_action(state, deterministic=True))
