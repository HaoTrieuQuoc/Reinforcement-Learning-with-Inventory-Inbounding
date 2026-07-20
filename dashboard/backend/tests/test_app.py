"""Tests for dashboard/backend/app.py's WebSocket contract.

Covers: FastAPI app with a /ws/simulation endpoint that streams a cached,
per-algorithm WeeklyRetailEnv rollout (52 weeks, m²-based), an `algo` query
param selecting between the 4 comparison algorithms, a `from_week` resume
param, and CORS restricted to the configured Vite dev origins (not a
wildcard).
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
sys.path.insert(0, REPO_ROOT)

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import config  # noqa: E402
from dashboard.backend import app as app_module  # noqa: E402
from dashboard.backend import rollout  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # Module-scoped: startup preloads SAC; other algorithms are computed and
    # cached on first use, then reused across every test below.
    with TestClient(app_module.app) as c:
        yield c


def test_app_module_is_importable_and_exposes_fastapi_app():
    assert app_module.app is not None


def test_websocket_sends_metadata_frame_before_week_records(client):
    with client.websocket_connect("/ws/simulation?algo=random") as ws:
        metadata = ws.receive_json()

        assert metadata["type"] == "metadata"
        assert metadata["algo"] == "random"
        assert metadata["total_weeks"] > 0

        assert len(metadata["product_labels"]) == config.NUM_PRODUCTS
        assert len(metadata["allocated_m2"]) == config.NUM_PRODUCTS
        assert metadata["periods"] == rollout.build_periods_metadata()
        assert metadata["service"] == rollout.build_service_metadata()
        assert metadata["economics"]["schema_version"] == 1
        assert len(metadata["economics"]["products"]) == config.NUM_PRODUCTS

        assert {a["key"] for a in metadata["algorithms"]} == set(rollout.ALGORITHM_KEYS)

        first_record = ws.receive_json()
        assert first_record["week"] == 1


def test_websocket_streams_records_in_week_order(client):
    with client.websocket_connect("/ws/simulation?algo=random") as ws:
        ws.receive_json()  # metadata frame

        seen_weeks = [ws.receive_json()["week"] for _ in range(5)]

        assert seen_weeks == sorted(seen_weeks)
        assert seen_weeks[0] == 1


def test_websocket_two_connections_receive_identical_records(client):
    with client.websocket_connect("/ws/simulation?algo=random") as ws_a:
        ws_a.receive_json()  # metadata
        records_a = [ws_a.receive_json() for _ in range(5)]

    with client.websocket_connect("/ws/simulation?algo=random") as ws_b:
        ws_b.receive_json()  # metadata
        records_b = [ws_b.receive_json() for _ in range(5)]

    assert records_a == records_b


def test_websocket_invalid_algo_closes_cleanly(client):
    # An unknown algo is rejected before accept(), so the connection itself
    # never opens — the raise happens on entering the context, not on the
    # first receive.
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/simulation?algo=not_a_real_algo"):
            pass


@pytest.mark.parametrize("algo", ["random", "q_learning", "sarsa", "sac"])
def test_websocket_accepts_every_algorithm(client, algo):
    with client.websocket_connect(f"/ws/simulation?algo={algo}") as ws:
        metadata = ws.receive_json()
        assert metadata["algo"] == algo


def test_websocket_invalid_from_week_closes_cleanly(client):
    with client.websocket_connect("/ws/simulation?algo=random&from_week=9999") as ws:
        with pytest.raises(Exception):
            ws.receive_json()


def test_websocket_valid_from_week_resumes_stream_at_that_week(client):
    resume_week = 10
    with client.websocket_connect(
        f"/ws/simulation?algo=random&from_week={resume_week}"
    ) as ws:
        ws.receive_json()  # metadata
        first_record = ws.receive_json()
        assert first_record["week"] == resume_week + 1


def test_websocket_applies_manual_demand_scenario(client):
    with client.websocket_connect(
        "/ws/simulation?algo=sac&demand=8,5,3,6,14&holiday_scale=1.7"
    ) as ws:
        metadata = ws.receive_json()
        assert metadata["scenario"] == {
            "normal_daily_demand": [8.0, 5.0, 3.0, 6.0, 14.0],
            "holiday_scale": 1.7,
        }
        assert ws.receive_json()["week"] == 1


def test_websocket_nondefault_economics_metadata_matches_record_costs(client, monkeypatch):
    effective = {
        "shortage_penalty_rate": 0.05,
        "annual_carrying_rate": 0.12,
        "margin_bonus_weight": 0.0148,
    }
    monkeypatch.setattr(rollout, "RUNTIME_ECONOMICS", effective)
    app_module._records_cache.clear()
    try:
        with client.websocket_connect(
            "/ws/simulation?algo=random&interval_ms=0&demand=20,15,8,15,30"
        ) as ws:
            metadata = ws.receive_json()
            assert metadata["economics"]["effective_rates"] == pytest.approx(effective)
            shortage_record = None
            for _ in range(rollout.NUM_WEEKS):
                record = ws.receive_json()
                if record["stockout_units"] > 0:
                    shortage_record = record
                    break
            assert shortage_record is not None
            expected = sum(
                units * cost * effective["shortage_penalty_rate"]
                for units, cost in zip(
                    shortage_record["stockout_units_pp"], config.PURCHASE_COST
                )
            )
            assert shortage_record["shortage"] == pytest.approx(expected, rel=1e-6)
    finally:
        app_module._records_cache.clear()


@pytest.mark.parametrize(
    "query",
    [
        "demand=1,2,3",
        "demand=0,2,3,4,5",
        "demand=a,2,3,4,5",
    ],
)
def test_websocket_rejects_invalid_manual_demand(client, query):
    with pytest.raises(Exception):
        with client.websocket_connect(f"/ws/simulation?algo=sac&{query}"):
            pass


def test_comparison_endpoint_returns_all_analysis_sections(client):
    response = client.get("/api/comparison")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload["results"]) == set(rollout.ALGORITHM_KEYS)
    assert payload["periods"] == rollout.build_periods_metadata()
    assert payload["economics"]["schema_version"] == 1
    assert payload["economics"]["effective_rates"]["shortage_penalty_rate"] == pytest.approx(
        config.SHORTAGE_PENALTY_RATE
    )
    assert len(payload["scenario"]["holidays"]) > 0
    for result in payload["results"].values():
        assert len(result["records"]) == rollout.NUM_WEEKS
        assert {
            "total_cost",
            "procurement",
            "storage",
            "shortage",
            "revenue",
            "profit",
            "stockout_units",
        }.issubset(result["totals"])


def test_cors_restricts_to_vite_dev_origins_not_wildcard(client):
    response = client.options(
        "/ws/simulation",
        headers={
            "Origin": "http://localhost:5175",
            "Access-Control-Request-Method": "GET",
        },
    )
    allow_origin = response.headers.get("access-control-allow-origin")
    assert allow_origin == "http://localhost:5175"
    assert allow_origin != "*"

    response_other = client.options(
        "/ws/simulation",
        headers={
            "Origin": "http://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response_other.headers.get("access-control-allow-origin") != "http://evil.example.com"
