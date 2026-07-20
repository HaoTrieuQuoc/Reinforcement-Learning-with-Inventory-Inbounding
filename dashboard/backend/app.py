"""FastAPI backend for the 3D dashboard.

Standalone: does not import from or modify pipeline.py. It reuses env/, agent/
and config.py as the simulation source of truth. Preloads SAC so the
preferred 3D view starts quickly, then computes the other algorithms once
on first use and streams the cached result over WebSocket.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from dashboard.backend import rollout

# Vite's dev port has moved before (5173 -> 5175 this session) and will
# likely move again — VITE_DEV_ORIGIN lets it be overridden without a code
# change, while 5175 stays allowed by default so today's dev setup keeps
# working out of the box.
VITE_DEV_ORIGINS = list({
    os.environ.get("VITE_DEV_ORIGIN", "http://localhost:5173"),
    "http://localhost:5175",
})
DEFAULT_INTERVAL_MS = 100

app = FastAPI(title="Warehouse 3D Dashboard Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=VITE_DEV_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

_records_cache: dict[tuple, list[dict]] = {}
_allocated_m2: list[float] | None = None
_rollout_lock = asyncio.Lock()


def _parse_demand(demand: str | None) -> tuple[float, ...] | None:
    if not demand:
        return None
    try:
        parsed = tuple(float(value) for value in demand.split(","))
    except ValueError as exc:
        raise ValueError("Nhu cầu phải là năm giá trị số.") from exc
    if len(parsed) != len(rollout.PRODUCT_LABELS) or any(
        value < 1 or value > 200 for value in parsed
    ):
        raise ValueError("Nhu cầu phải gồm năm giá trị trong khoảng 1–200.")
    return parsed


async def _get_cached_rollout(
    algo: str,
    demand: tuple[float, ...] | None = None,
    holiday_scale: float = 1.0,
):
    """Compute each algorithm's rollout exactly once and cache it for the
    process lifetime — every connection/reconnect (including switching the
    dashboard's algorithm dropdown) replays the same cached array rather
    than triggering a new rollout.
    """
    global _allocated_m2
    if _allocated_m2 is None:
        _allocated_m2 = rollout.compute_allocated_m2().tolist()
    economics = rollout.runtime_economics()
    cache_key = (algo, demand, holiday_scale, rollout.economics_cache_key(economics))
    if cache_key not in _records_cache:
        # Q-learning and SARSA both seed NumPy's process-global RNG. Keep
        # their first computations serialized so two simultaneous browser
        # connections cannot corrupt each other's reproducibility.
        async with _rollout_lock:
            if cache_key not in _records_cache:
                _records_cache[cache_key] = await asyncio.to_thread(
                    rollout.run_rollout,
                    algo,
                    rollout.DEFAULT_SEED,
                    demand,
                    holiday_scale,
                    economics,
                )
    economics_env = rollout._make_env(
        rollout.DEFAULT_SEED,
        demand=demand,
        holiday_scale=holiday_scale,
        economics=economics,
    )
    return (
        _records_cache[cache_key],
        _allocated_m2,
        rollout.build_economics_metadata(economics_env),
    )


@app.on_event("startup")
async def _startup_load_rollout():
    # The 3D dashboard opens on SAC. Preload only that fast checkpoint-backed
    # rollout; training Q-learning/SARSA here made Vite appear ready while
    # the WebSocket endpoint remained unavailable for tens of seconds.
    global _allocated_m2
    _allocated_m2 = rollout.compute_allocated_m2().tolist()
    await _get_cached_rollout("sac")


@app.get("/api/comparison")
async def comparison(
    demand: str | None = Query(default=None),
    holiday_scale: float = Query(default=1.0, ge=0.5, le=5.0),
):
    """Return all four-policy comparison data on explicit request."""
    try:
        demand_values = _parse_demand(demand)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results = {}
    for algorithm in rollout.ALGORITHMS:
        key = algorithm["key"]
        records, _, economics = await _get_cached_rollout(key, demand_values, holiday_scale)
        totals = {
            field: sum(float(record[field]) for record in records)
            for field in ("total_cost", "procurement", "storage", "shortage", "revenue")
        }
        totals["profit"] = totals["revenue"] - totals["total_cost"]
        totals["stockout_units"] = sum(int(record["stockout_units"]) for record in records)
        results[key] = {
            "label": algorithm["label"],
            "totals": totals,
            "records": records,
        }

    scaled_holidays = rollout.build_holidays(holiday_scale)
    return {
        "algorithms": rollout.ALGORITHMS,
        "product_labels": rollout.PRODUCT_LABELS,
        "periods": rollout.build_periods_metadata(),
        "service": rollout.build_service_metadata(),
        "economics": economics,
        "scenario": {
            "normal_daily_demand": list(demand_values) if demand_values else list(
                map(float, rollout.config.BUSINESS_CONFIG["normal_daily_demand"])
            ),
            "holiday_scale": holiday_scale,
            "holidays": [
                {
                    "day": day,
                    "name": values["name"],
                    "peak_per_product": values["peak_per_product"].tolist(),
                }
                for day, values in scaled_holidays.items()
            ],
        },
        "results": results,
    }


@app.websocket("/ws/simulation")
async def stream_simulation(
    websocket: WebSocket,
    algo: str = Query(default="sac"),
    from_week: int | None = Query(default=None),
    interval_ms: int = Query(default=DEFAULT_INTERVAL_MS),
    demand: str | None = Query(default=None),
    holiday_scale: float = Query(default=1.0, ge=0.5, le=5.0),
):
    if algo not in rollout.ALGORITHM_KEYS:
        await websocket.close(code=1008)
        return

    try:
        demand_values = _parse_demand(demand)
    except ValueError:
        await websocket.close(code=1008)
        return

    records, allocated_m2, economics = await _get_cached_rollout(
        algo, demand_values, holiday_scale
    )
    await websocket.accept()

    start_index = 0
    if from_week is not None:
        if from_week < 0 or from_week > len(records) - 1:
            await websocket.close(code=1008)
            return
        start_index = from_week

    await websocket.send_json({
        "type": "metadata",
        "algo": algo,
        "algorithms": rollout.ALGORITHMS,
        "total_weeks": len(records),
        "product_labels": rollout.PRODUCT_LABELS,
        "allocated_m2": allocated_m2,
        "retail_footprint_m2": rollout.RETAIL_FOOTPRINT_M2.tolist(),
        "retail_store_area_m2": float(rollout.RETAIL_STORE_AREA_M2),
        "holidays": rollout.HOLIDAYS,
        "periods": rollout.build_periods_metadata(),
        "service": rollout.build_service_metadata(),
        "economics": economics,
        "scenario": {
            "normal_daily_demand": list(demand_values) if demand_values else list(
                map(float, rollout.config.BUSINESS_CONFIG["normal_daily_demand"])
            ),
            "holiday_scale": holiday_scale,
        },
    })

    try:
        for record in records[start_index:]:
            await websocket.send_json(record)
            await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return
