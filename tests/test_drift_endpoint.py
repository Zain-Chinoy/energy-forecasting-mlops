import importlib.util
import random
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.app import EXAMPLE_REQUEST, app
from src.drift import MIN_REQUESTS, RecentRequests, live_drift

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "send_requests.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("send_requests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def client():
    with TestClient(app) as test_client:  # a fresh lifespan, so a fresh empty window
        yield test_client


def send(client, scenario: str, n: int, seed: int = 1):
    rng = random.Random(seed)
    script = _load_script()
    for _ in range(n):
        assert client.post("/predict", json=script.make_request(rng, scenario)).status_code == 200


def test_drift_without_requests_reports_insufficient_data(client):
    body = client.get("/drift").json()
    assert body["status"] == "insufficient_data"
    assert body["n_recent"] == 0 and body["features"] == []
    assert body["min_requests"] == MIN_REQUESTS


def test_normal_traffic_does_not_raise_an_alert(client):
    send(client, "normal", 120)
    body = client.get("/drift").json()
    assert body["n_recent"] == 120
    assert body["status"] in {"ok", "warning"}
    assert not [f for f in body["features"] if f["status"] == "alert"]


def test_hot_traffic_raises_a_temperature_alert(client):
    send(client, "hot", 60)
    body = client.get("/drift").json()
    assert body["status"] == "alert"
    alerts = {f["feature"] for f in body["features"] if f["status"] == "alert"}
    assert alerts & {"T2M_toc", "T2M_san", "T2M_dav"}
    assert body["features"][0]["status"] == "alert"  # most drifted first


def test_explain_and_chart_requests_also_count(client):
    client.post("/predict", json=EXAMPLE_REQUEST)
    client.post("/explain", json=EXAMPLE_REQUEST)
    client.post("/explain/chart", json=EXAMPLE_REQUEST)
    assert client.get("/drift").json()["n_recent"] == 3


def test_invalid_requests_are_not_recorded(client):
    assert client.post("/predict", json={**EXAMPLE_REQUEST, "T2M_toc": 999}).status_code == 422
    assert client.get("/drift").json()["n_recent"] == 0


def test_drift_page_is_not_counted_in_stats(client):
    client.get("/drift")
    assert "/drift" not in client.get("/stats").json()["by_endpoint"]


def test_window_keeps_only_the_latest_requests():
    window = RecentRequests(["a"], maxlen=3)
    for value in range(5):
        window.record({"a": value})
    assert len(window) == 3
    assert list(window.frame()["a"]) == [2.0, 3.0, 4.0]


def test_live_drift_unit_alert_and_ok():
    reference = pd.DataFrame({"a": [0.0, 10.0] * 25})
    ok, hot = RecentRequests(["a"]), RecentRequests(["a"])
    for value in [0.0, 10.0] * 20:
        ok.record({"a": value})
    for _ in range(40):
        hot.record({"a": 10.0})
    assert live_drift(reference, ok)["status"] == "ok"
    assert live_drift(reference, hot)["status"] == "alert"
