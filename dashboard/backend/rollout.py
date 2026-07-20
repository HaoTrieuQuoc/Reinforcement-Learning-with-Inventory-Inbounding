"""Self-contained rollout wrapper for the 3D dashboard backend.

Backend khởi động độc lập, tải checkpoint một lần và phát dữ liệu của Random,
Q-learning, SARSA và SAC-AlphaLR qua REST/WebSocket. Nó dùng trực tiếp weekly
retail model làm source of truth và không thay đổi env/, agent/ hoặc config.py.
"""

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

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
# actor_service.pth is trained for the fixed-area, two-delivery weekly contract
# and the >30-unit tail-service reward. Older actor_margin/actor checkpoints use
# the same tensor shapes but a different action meaning, so they are no longer
# safe runtime fallbacks for this environment.
BASELINE_ACTOR_PATH = os.path.join(REPO_ROOT, "outputs", "actor_service.pth")
SERVICE_ACTOR_PATH = BASELINE_ACTOR_PATH
RELEASE_MANIFEST_PATH = os.path.join(REPO_ROOT, "outputs", "economics_release.json")


def resolve_runtime_release(
    manifest_path=RELEASE_MANIFEST_PATH,
    fallback_actor=BASELINE_ACTOR_PATH,
    expected_actor=SERVICE_ACTOR_PATH,
):
    """Use a release only when manifest, checkpoint, hash and shape agree."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return str(fallback_actor), None, {"status": "fallback", "reason": "manifest_missing"}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint = manifest["checkpoint"]
        economics = manifest["effective_economics"]
        actor_path = (Path(REPO_ROOT) / checkpoint["path"]).resolve()
        if actor_path != Path(expected_actor).resolve():
            raise ValueError("release checkpoint path is not the approved target")
        if manifest.get("schema_version") != 1 or manifest.get("status") != "released" or checkpoint.get("state_dim") != 26 or checkpoint.get("action_dim") != 5:
            raise ValueError("invalid release status or architecture")
        if set(economics) != {"shortage_penalty_rate", "margin_bonus_weight", "annual_carrying_rate"}:
            raise ValueError("invalid effective economics")
        if not all(np.isfinite(value) and value >= 0 for value in economics.values()):
            raise ValueError("effective economics must be finite and nonnegative")
        digest = hashlib.sha256(actor_path.read_bytes()).hexdigest()
        if digest != checkpoint["sha256"]:
            raise ValueError("checkpoint hash mismatch")
        state = torch.load(actor_path, map_location="cpu")
        if state["fc1.weight"].shape[1] != 26 or state["mean.weight"].shape[0] != 5:
            raise ValueError("checkpoint tensor shape mismatch")
        return str(actor_path), dict(economics), {
            "status": "released",
            "run_id": manifest.get("run_id"),
            "manifest": str(manifest_path),
        }
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
        json.JSONDecodeError,
    ):
        return str(fallback_actor), None, {"status": "fallback", "reason": "invalid_release"}


ACTOR_PATH, RUNTIME_ECONOMICS, RELEASE_INFO = resolve_runtime_release()

PRODUCT_LABELS = ["iPhone", "iPad", "MacBook", "Apple Watch", "AirPods"]

# Algorithm keys in the dashboard comparison order.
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
# Hard-cap at 52 weeks so the dashboard reports one 364-day comparison year.
NUM_WEEKS = 52

def runtime_economics() -> dict[str, float]:
    """Return a detached snapshot suitable for cache keys and env creation."""
    return dict(RUNTIME_ECONOMICS or {})


def economics_cache_key(economics: dict[str, float] | None = None) -> tuple:
    return tuple(sorted((economics if economics is not None else runtime_economics()).items()))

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


def build_periods_metadata() -> dict:
    return {
        "schema_version": 2,
        "step_unit": "week",
        "step_days": 7,
        "replenishments_per_week": len(config.RETAIL_REPLENISHMENT_DAYS),
        "replenishment_days": list(config.RETAIL_REPLENISHMENT_DAYS),
        "comparison_weeks": NUM_WEEKS,
        "simulation_days": NUM_WEEKS * 7,
        "record_financial_period": "per_week",
    }


def build_service_metadata() -> dict:
    """Expose fixed-capacity service targets and reward-shaping boundary."""
    return {
        "schema_version": 1,
        "retail_store_area_m2": float(RETAIL_STORE_AREA_M2),
        "target_fill_rate": config.TARGET_FILL_RATE,
        "warning_fill_rate": config.WARNING_FILL_RATE,
        "target_max_end_inventory_days": config.TARGET_MAX_END_INVENTORY_DAYS,
        "weekly_stockout_target_units": config.WEEKLY_STOCKOUT_TARGET_UNITS,
        "service_excess_penalty_rate": config.SERVICE_EXCESS_PENALTY_RATE,
        "service_fill_gap_penalty_rate": config.SERVICE_FILL_GAP_PENALTY_RATE,
        "inventory_excess_penalty_rate": config.INVENTORY_EXCESS_PENALTY_RATE,
    }


def build_economics_metadata(env: WeeklyRetailEnv | None = None) -> dict:
    """Describe the exact economics used by a rollout, with provenance."""
    effective = (env or _make_env(DEFAULT_SEED)).effective_economics()
    nominal_purchase_cost = np.asarray(effective["purchase_cost"], dtype=np.float64)
    procurement_weight = np.asarray(config.PROCUREMENT_WEIGHT, dtype=np.float64)
    effective_procurement_cost = nominal_purchase_cost * procurement_weight
    retail_price = np.asarray(effective["retail_price"], dtype=np.float64)
    gross_profit = retail_price - effective_procurement_cost
    return {
        "schema_version": 1,
        "currency": "VND",
        "products": PRODUCT_LABELS.copy(),
        "effective_rates": {
            "shortage_penalty_rate": effective["shortage_penalty_rate"],
            "annual_carrying_rate": effective["annual_carrying_rate"],
            "margin_bonus_weight": effective["margin_bonus_weight"],
        },
        "purchase_cost_vnd_per_unit": nominal_purchase_cost.tolist(),
        "procurement_weight": procurement_weight.tolist(),
        "effective_procurement_cost_vnd_per_unit": effective_procurement_cost.tolist(),
        "retail_price_vnd_per_unit": retail_price.tolist(),
        "gross_profit_vnd_per_unit": gross_profit.tolist(),
        "gross_markup_on_cost": np.divide(
            gross_profit,
            effective_procurement_cost,
            out=np.zeros_like(gross_profit),
            where=effective_procurement_cost > 0,
        ).tolist(),
        "gross_margin_on_revenue": np.divide(
            gross_profit,
            retail_price,
            out=np.zeros_like(gross_profit),
            where=retail_price > 0,
        ).tolist(),
        "storage_cost_vnd_per_unit_day": effective["retail_storage_cost_day"].tolist(),
        "shortage_cost_vnd_per_unmet_unit": effective["shortage_penalty"].tolist(),
        "units": {
            "record_costs": "VND/week",
            "comparison_totals": "VND/52 weeks",
            "purchase_and_retail": "VND/unit",
            "storage": "VND/unit/day",
            "shortage": "VND/unmet unit",
            "gross_profit": "VND/sold unit before storage and shortage",
        },
        "sources": [
            {
                "metric": "inventory_carrying_rate_annual",
                "status": "derived_estimate",
                "url": "https://www.inflowinventory.com/blog/what-are-inventory-carrying-costs-and-how-are-they-calculated",
                "observation_period": "20-30% benchmark, accessed 2026-07-20; 20% lower bound used",
            },
            {
                "metric": "vietnam_warehouse_rent",
                "status": "market_benchmark",
                "url": "https://industrial.savills.com.vn/price-of-warehouse-for-lease-in-vietnam/",
                "observation_period": "H1 2025 Vietnam premium warehouse rent",
            },
            {
                "metric": "purchase_cost",
                "status": "private_not_available",
                "url": "https://www.apple.com/vn/shop/buy-iphone",
                "observation_period": "Public retail reference accessed 2026-07-20; distributor invoice unavailable",
            },
            {
                "metric": "shortage_penalty_rate",
                "status": "assumption",
                "url": "https://www.oracle.com/retail/fashion/retail-inventory-management/",
                "observation_period": "Model service-level surcharge documented 2026-07-20",
            },
        ],
    }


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
    economics: dict[str, float] | None = None,
) -> WeeklyRetailEnv:
    generator = HolidayDemandGenerator(
        mean=demand,
        holidays=build_holidays(holiday_scale),
        seed=seed,
    )
    effective = RUNTIME_ECONOMICS if economics is None else economics
    return WeeklyRetailEnv(demand_generator=generator, **(effective or {}))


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
            "order_qty_initial": np.asarray(info["order_qty_initial"]).tolist(),
            "order_qty_midweek": np.asarray(info["order_qty_midweek"]).tolist(),
            "replenishments_per_week": int(info["replenishments_per_week"]),
            "replenishment_days": list(info["replenishment_days"]),
            "inventory_after_order": np.asarray(info["inventory_after_order"]).tolist(),
            "inventory_after_midweek_order": np.asarray(
                info["inventory_after_midweek_order"]
            ).tolist(),
            "inventory_after": np.asarray(info["inventory_after"]).tolist(),
            "inventory_footprint": np.asarray(info["inventory_footprint"]).tolist(),
            "inventory_footprint_after_order": np.asarray(
                info["inventory_footprint_after_order"]
            ).tolist(),
            "inventory_footprint_after_midweek_order": np.asarray(
                info["inventory_footprint_after_midweek_order"]
            ).tolist(),
            "retail_m2_after_order": float(info["retail_m2_after_order"]),
            "retail_m2_after_midweek_order": float(
                info["retail_m2_after_midweek_order"]
            ),
            "retail_m2_peak_after_replenishment": float(
                info["retail_m2_peak_after_replenishment"]
            ),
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
            "weekly_stockout_target_units": int(
                info["weekly_stockout_target_units"]
            ),
            "service_excess_penalty": float(info["service_excess_penalty"]),
            "service_excess_penalty_pp": np.asarray(
                info["service_excess_penalty_pp"]
            ).tolist(),
            "service_fill_gap_penalty": float(info["service_fill_gap_penalty"]),
            "service_fill_gap_penalty_pp": np.asarray(
                info["service_fill_gap_penalty_pp"]
            ).tolist(),
            "service_reward_penalty": float(info["service_reward_penalty"]),
            "service_reward_penalty_pp": np.asarray(
                info["service_reward_penalty_pp"]
            ).tolist(),
            "inventory_excess_penalty": float(info["inventory_excess_penalty"]),
            "inventory_excess_penalty_pp": np.asarray(
                info["inventory_excess_penalty_pp"]
            ).tolist(),
            "inventory_excess_units_pp": np.asarray(
                info["inventory_excess_units_pp"]
            ).tolist(),
            "reward_shaping_penalty": float(info["reward_shaping_penalty"]),
            "reward_shaping_penalty_pp": np.asarray(
                info["reward_shaping_penalty_pp"]
            ).tolist(),
            "stockout_units_pp": np.asarray(info["stockout_units_pp"]).tolist(),
            "shortage_cost_pp": np.asarray(info["shortage_cost_pp"]).tolist(),
            "demand_units_pp": np.asarray(info["demand_units_pp"]).tolist(),
            "sold_units_pp": np.asarray(info["sold_units_pp"]).tolist(),
            "fill_rate_pp": np.asarray(info["fill_rate_pp"]).tolist(),
            "fill_rate_total": float(info["fill_rate_total"]),
            "inventory_days_pp": np.asarray(info["inventory_days_pp"]).tolist(),
            "stockout_days_pp": np.asarray(info["stockout_days_pp"]).tolist(),
            "service_target_fill_rate": float(info["service_target_fill_rate"]),
            "target_max_inventory_days": float(info["target_max_inventory_days"]),
            "profit": float(info["revenue"] - info["total_cost"]),
        })

    return records


def _load_sac_actor():
    """Load the WeeklyRetailEnv-compatible trained checkpoint."""
    if not os.path.exists(ACTOR_PATH):
        raise FileNotFoundError(
            f"Trained checkpoint not found at {ACTOR_PATH}. "
            "Provide an SAC actor trained for WeeklyRetailEnv (state=26, action=5)."
        )

    state_dim = WeeklyRetailEnv.state_dim
    agent = SACAlphaLR(
        state_dim,
        config.NUM_PRODUCTS,
        config.MAX_ORDER,
        "cpu",
        service_projection=True,
    )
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
            f"{ACTOR_PATH} is incompatible with WeeklyRetailEnv; "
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
    economics: dict[str, float] | None = None,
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
        env = _make_env(seed, demand_array, holiday_scale, economics)
        return _rollout_with_policy(env, lambda state: np.random.uniform(0, config.MAX_ORDER))

    if algo in ("q_learning", "sarsa"):
        np.random.seed(seed)
        agent = QLearningAgent() if algo == "q_learning" else SARSAAgent()
        agent.train_episode(
            _make_env(seed, demand_array, holiday_scale, economics),
            episodes=TRAIN_EPISODES,
        )
        env = _make_env(seed, demand_array, holiday_scale, economics)
        return _rollout_with_policy(env, lambda state: agent.act(state, train=False))

    agent = _load_sac_actor()
    env = _make_env(seed, demand_array, holiday_scale, economics)
    return _rollout_with_policy(env, lambda state: agent.select_action(state, deterministic=True))
