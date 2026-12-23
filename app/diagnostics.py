"""Flask diagnostics. Route registration and access control live in app.app."""

from pathlib import Path

from flask import Response, jsonify

from app.monitoring import DriftMonitor
from utils import inference, screener


def health() -> Response:
    loaded = screener.models_loaded()
    payload = {"status": "ok", "model": "loaded" if loaded else "not loaded"}
    if loaded and (info := screener.model_info()) is not None:
        payload["model_info"] = info
    return jsonify(payload)


def ready() -> tuple[Response, int]:
    try:
        if screener.models_loaded():
            count = screener.ensure_ready()
        else:
            count = inference.run(screener.ensure_ready, timeout=30)
    except Exception:
        # Third-party initialization errors may include paths or input data.
        return jsonify(status="unavailable", error="Inference unavailable"), 503
    return jsonify(status="ready", n_classes=count), 200


def monitoring_drift(monitor: DriftMonitor, path: str | Path) -> tuple[Response, int]:
    try:
        report = monitor.report_for(path)
    except (OSError, ValueError):
        return (
            jsonify(status="unavailable", error="No compatible baseline available"),
            503,
        )
    if report["status"] == "unavailable":
        return jsonify(report), 503
    report["recommendation"] = {
        "green": "Continue monitoring.",
        "yellow": "Investigate changes in the prediction mix.",
        "red": "Review input quality and evaluate performance on authorized labels.",
    }[report["status"]]
    return jsonify(report), 200
