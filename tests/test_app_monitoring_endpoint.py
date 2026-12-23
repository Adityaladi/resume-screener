"""Synthetic diagnostics with isolated authentication and observations."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from types import SimpleNamespace

import pytest

from app.monitoring import DriftMonitor
from config.categories import VALID_CATEGORIES
from utils import screener


@pytest.fixture
def diagnostics(flask_client, monkeypatch, tmp_path):
    from app import app as api
    from app.security import SecurityConfig

    monkeypatch.setattr(SecurityConfig, "API_KEY_REQUIRED", True)
    monkeypatch.setattr(SecurityConfig, "API_KEYS", ["synthetic"])
    monkeypatch.setattr(SecurityConfig, "API_KEY_HEADER", "X-Test-Key")
    monitor = DriftMonitor(VALID_CATEGORIES)
    path = tmp_path / "private-baseline.json"
    monkeypatch.setattr(api, "_drift_monitor", monitor)
    monkeypatch.setattr(api, "DRIFT_BASELINE_PATH", path)
    return flask_client, monitor, path


def test_public_liveness_and_cached_readiness(diagnostics, monkeypatch):
    client, monitor, _ = diagnostics
    builds = []

    def build(directory):
        builds.append(directory)
        if len(builds) == 1:
            raise RuntimeError("private-path")
        encoder = SimpleNamespace(classes_=VALID_CATEGORIES)
        classifier = SimpleNamespace(st_model_name_="all-mpnet-base-v2")
        return screener.Runtime(directory, classifier, encoder, object())

    monkeypatch.setattr(screener, "_build_runtime", build)
    assert client.get("/health").json["model"] == "not loaded"
    assert not builds
    response = client.get("/ready")
    assert response.status_code == 503 and b"private-path" not in response.data
    assert client.get("/health").status_code == 200
    for _ in range(2):
        response = client.get("/ready")
        assert response.status_code == 200 and response.json["n_classes"] == 15
    assert len(builds) == 2
    loaded = client.get("/health").json
    assert loaded["model"] == "loaded"
    assert loaded["model_info"] == {
        "classifier_type": "SimpleNamespace",
        "embedding_model": "all-mpnet-base-v2",
        "trained_with_embedding": "all-mpnet-base-v2",
    }
    assert not monitor.predictions
    screener.reset_models()
    assert client.get("/health").json["model"] == "not loaded"


def test_health_does_not_wait_for_initialization(diagnostics):
    client, _, _ = diagnostics
    with ThreadPoolExecutor(max_workers=1) as pool:
        with screener._lock:
            response = pool.submit(client.get, "/health").result(timeout=2)
    assert response.status_code == 200 and response.json["model"] == "not loaded"


def test_cold_readiness_respects_admission(diagnostics, monkeypatch):
    from utils import inference

    client, _, _ = diagnostics
    monkeypatch.setattr(inference, "_capacity", BoundedSemaphore(0))
    monkeypatch.setattr(screener, "ensure_ready", lambda: 15)
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def test_drift_requires_auth_and_valid_baseline(diagnostics):
    client, monitor, path = diagnostics
    assert client.get("/monitoring/drift").status_code == 401

    def drift():
        return client.get("/monitoring/drift", headers={"X-Test-Key": "synthetic"})

    missing = drift()
    assert missing.status_code == 503 and missing.json["status"] == "unavailable"
    assert "baseline" in missing.json["error"].lower()
    assert path.name not in missing.get_data(as_text=True)
    reference = DriftMonitor(VALID_CATEGORIES)
    reference.record_predictions(["DATA-SCIENCE", "CHEF"])
    reference.save_current_as_baseline(path)
    empty = drift()
    assert empty.status_code == 503 and empty.json["n_predictions"] == 0
    assert "psi" not in empty.json
    monitor.record_predictions(["DATA-SCIENCE", "CHEF"])
    response = drift()
    assert response.status_code == 200
    report = response.json
    assert report["status"] == "green" and report["psi"] == 0
    assert report["message"] and report["timestamp"]
    assert report["n_predictions"] == 2
    assert "continue" in report["recommendation"].lower()
    assert report["categories"] == VALID_CATEGORIES
    monitor.record_predictions(["CHEF"] * 20)
    assert drift().json["status"] == "red"
    path.write_text("{")
    assert drift().status_code == 503
