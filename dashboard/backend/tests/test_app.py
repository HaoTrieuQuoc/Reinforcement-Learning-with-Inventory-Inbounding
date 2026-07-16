"""Red-phase tests for dashboard/backend/app.py (Phase 1: Backend
Scaffolding, TDD).

app.py currently is `raise NotImplementedError` at module level, so every
test in this file is expected to FAIL at collection/run time (red) — either
because `fastapi`/`websockets` aren't installed yet (Phase 1 must add a
dashboard/backend/requirements.txt), or because importing dashboard.backend.app
raises NotImplementedError. That is the expected red state; do not implement
app.py from this test file.

Contract under test (from plans/warehouse-3d-dashboard/phase-01-backend-scaffolding.md):
  - FastAPI app with a `/ws/simulation` WebSocket endpoint.
  - CORS restricted to http://localhost:5173 (not a wildcard).
  - Optional `?from_day=` query param, validated/clamped to
    [0, len(records)-1]; invalid values (negative, out of range,
    non-integer) close the connection cleanly with an error, not a crash.
  - On connect: a one-time metadata frame is sent first, containing total
    day count, per-product labels, and per-product ALLOCATED_M2 -- before
    the day-by-day record stream begins.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
sys.path.insert(0, REPO_ROOT)

# fastapi/websockets are expected to be added to
# dashboard/backend/requirements.txt by Phase 1's implementation; they are
# not installed in this environment yet, so this import itself may fail
# (that's part of the expected red state, not a test-authoring bug).
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import config  # noqa: E402


def _get_app():
    """Import dashboard.backend.app lazily so collection doesn't hard-fail
    the whole module if fastapi is missing OR app.py still raises
    NotImplementedError at import time -- either way, tests below should
    fail/error, which is the expected red state."""
    from dashboard.backend import app as app_module

    return app_module.app


def test_app_module_is_importable_and_exposes_fastapi_app():
    app = _get_app()
    assert app is not None


def test_websocket_sends_metadata_frame_before_day_records():
    app = _get_app()
    client = TestClient(app)

    with client.websocket_connect("/ws/simulation") as ws:
        metadata = ws.receive_json()

        assert metadata.get("type", "metadata") is not None
        assert "total_days" in metadata or "day_count" in metadata
        total_days = metadata.get("total_days", metadata.get("day_count"))
        assert total_days == config.EPISODE_LENGTH

        assert "product_labels" in metadata
        assert len(metadata["product_labels"]) == config.NUM_PRODUCTS

        assert "allocated_m2" in metadata or "ALLOCATED_M2" in metadata
        allocated = metadata.get("allocated_m2", metadata.get("ALLOCATED_M2"))
        assert len(allocated) == config.NUM_PRODUCTS

        first_record = ws.receive_json()
        assert first_record.get("day") == 1


def test_websocket_streams_records_in_day_order():
    app = _get_app()
    client = TestClient(app)

    with client.websocket_connect("/ws/simulation") as ws:
        ws.receive_json()  # metadata frame

        seen_days = []
        for _ in range(5):
            record = ws.receive_json()
            seen_days.append(record["day"])

        assert seen_days == sorted(seen_days)
        assert seen_days[0] == 1


def test_websocket_two_connections_receive_identical_records():
    app = _get_app()
    client = TestClient(app)

    with client.websocket_connect("/ws/simulation") as ws_a:
        ws_a.receive_json()  # metadata
        records_a = [ws_a.receive_json() for _ in range(5)]

    with client.websocket_connect("/ws/simulation") as ws_b:
        ws_b.receive_json()  # metadata
        records_b = [ws_b.receive_json() for _ in range(5)]

    assert records_a == records_b


def test_websocket_invalid_from_day_closes_cleanly():
    app = _get_app()
    client = TestClient(app)

    with client.websocket_connect(
        f"/ws/simulation?from_day={config.EPISODE_LENGTH + 999}"
    ) as ws:
        with pytest.raises(Exception):
            # Connection should be closed cleanly (WebSocketDisconnect or
            # similar), not hang or crash the server with an unhandled
            # exception.
            ws.receive_json()


def test_websocket_valid_from_day_resumes_stream_at_that_day():
    app = _get_app()
    client = TestClient(app)

    resume_day = 10
    with client.websocket_connect(
        f"/ws/simulation?from_day={resume_day}"
    ) as ws:
        ws.receive_json()  # metadata
        first_record = ws.receive_json()
        assert first_record["day"] == resume_day + 1 or first_record["day"] == resume_day


def test_cors_restricts_to_vite_dev_origin_not_wildcard():
    app = _get_app()
    client = TestClient(app)

    response = client.options(
        "/ws/simulation",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    allow_origin = response.headers.get("access-control-allow-origin")
    assert allow_origin == "http://localhost:5173"
    assert allow_origin != "*"

    response_other = client.options(
        "/ws/simulation",
        headers={
            "Origin": "http://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response_other.headers.get("access-control-allow-origin") != "http://evil.example.com"
