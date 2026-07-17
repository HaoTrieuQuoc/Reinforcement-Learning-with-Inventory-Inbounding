"""FastAPI backend for the 3D dashboard.

Standalone: does not import from or modify ui/app.py, pipeline.py, env/,
agent/, or config.py's dashboard-specific values. Runs the rollout exactly
once at startup (plan.md Research Summary item 5) and streams the cached
result over WebSocket to every connection.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

import config
from dashboard.backend import rollout

VITE_DEV_ORIGIN = "http://localhost:5173"
DEFAULT_INTERVAL_MS = 100

app = FastAPI(title="Warehouse 3D Dashboard Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[VITE_DEV_ORIGIN],
    allow_methods=["*"],
    allow_headers=["*"],
)

_records: list[dict] | None = None
_allocated_cartons: list[float] | None = None


def _get_cached_rollout():
    """Compute the rollout exactly once and cache it for the process
    lifetime — every connection/reconnect replays the same cached array
    rather than triggering a new rollout (plan.md Research Summary item 5).
    """
    global _records, _allocated_cartons
    if _records is None:
        _records = rollout.run_rollout()
        _allocated_cartons = rollout.compute_allocated_cartons().tolist()
    return _records, _allocated_cartons


@app.on_event("startup")
def _startup_load_rollout():
    # Fail fast at startup if the checkpoint is missing, rather than
    # crashing opaquely on the first WebSocket connection.
    _get_cached_rollout()


@app.websocket("/ws/simulation")
async def stream_simulation(
    websocket: WebSocket,
    from_day: int | None = Query(default=None),
    interval_ms: int = Query(default=DEFAULT_INTERVAL_MS),
):
    records, allocated_cartons = _get_cached_rollout()
    await websocket.accept()

    start_index = 0
    if from_day is not None:
        if from_day < 0 or from_day > len(records) - 1:
            await websocket.close(code=1008)
            return
        start_index = from_day

    await websocket.send_json({
        "type": "metadata",
        "total_days": len(records),
        "product_labels": rollout.PRODUCT_LABELS,
        "allocated_cartons": allocated_cartons,
        "rack_groups": rollout.RACK_GROUPS,
        "rack_capacity_cartons": config.RACK_CAPACITY_CARTONS,
        "holidays": rollout.HOLIDAYS,
    })

    try:
        for record in records[start_index:]:
            await websocket.send_json(record)
            await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return
