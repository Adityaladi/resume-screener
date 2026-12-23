"""
tests/test_monitoring.py
------------------------
Tests for production drift monitoring module.

Covers:
    - Population Stability Index (PSI) calculation
    - Distribution drift detection
    - Baseline management
    - Alert thresholds
"""

import json

import numpy as np
import pytest

from app.monitoring import DriftMonitor, compute_prediction_distribution
from config.categories import VALID_CATEGORIES


def test_revision_labels_and_mass():
    dist = compute_prediction_distribution(["DATA-SCIENCE", "CHEF"], VALID_CATEGORIES)
    assert dist.sum() == 1
    assert (
        VALID_CATEGORIES
        == (
            "ADVOCATE AGRICULTURE AVIATION BUSINESS CHEF CONSTRUCTION CREATIVE "
            "DATA-SCIENCE ENGINEERING FINANCE HEALTH-FITNESS HUMAN-RESOURCES "
            "SALES TEACHER TECHNOLOGY"
        ).split()
    )
    assert dist[7] == dist[4] == 0.5


def test_unknown_label_rejects_whole_batch():
    monitor = DriftMonitor(VALID_CATEGORIES)
    with pytest.raises(ValueError, match="Unknown"):
        monitor.record_predictions(["CHEF", "HR"])
    assert not monitor.predictions
    with pytest.raises(ValueError, match="Unknown"):
        compute_prediction_distribution(["HR"], VALID_CATEGORIES)


def test_encoder_authority_and_bounded_serving_window(flask_client, monkeypatch):
    from types import SimpleNamespace

    from app.app import _drift_monitor
    from utils import screener

    assert _drift_monitor.categories == VALID_CATEGORIES
    runtime = SimpleNamespace(
        directory=screener.bundle_dir(),
        encoder=SimpleNamespace(classes_=VALID_CATEGORIES[::-1]),
    )
    monkeypatch.setattr(screener, "_runtime", runtime)
    with pytest.raises(ValueError, match="label order"):
        _drift_monitor.record_prediction("CHEF")
    runtime.encoder.classes_ = VALID_CATEGORIES
    _drift_monitor.record_predictions(["SALES"] + ["BUSINESS"] * 10000)
    assert _drift_monitor.predictions == ["BUSINESS"] * 10000
    _drift_monitor.record_prediction("SALES")
    assert _drift_monitor.predictions[-1] == "SALES"


@pytest.mark.parametrize(
    "bad", ["digest", "order", "legacy", "negative", "mass", "nan", "missing"]
)
def test_invalid_replacement_invalidates_baseline(tmp_path, bad):
    path = tmp_path / "baseline.json"
    monitor = DriftMonitor(VALID_CATEGORIES)
    monitor.record_predictions(VALID_CATEGORIES)
    monitor.save_current_as_baseline(path)
    assert monitor.load_baseline(path)
    assert monitor.check_drift()["status"] == "green"
    data = json.loads(path.read_text())
    if bad == "digest":
        data["metadata"]["artifact_sha256"] = "0" * 64
    elif bad == "order":
        data["metadata"]["categories"].reverse()
    elif bad == "legacy":
        data["distribution"] = [1 / 24] * 24
    elif bad == "missing":
        del data["metadata"]
    else:
        data["distribution"][0] = {"negative": -1, "mass": 0, "nan": float("nan")}[bad]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="baseline"):
        monitor.load_baseline(path)
    assert monitor.baseline is None


@pytest.fixture
def sample_baseline_distribution():
    """Sample baseline distribution for testing."""
    return np.array([0.1, 0.15, 0.25, 0.2, 0.15, 0.1, 0.05])


@pytest.fixture
def sample_current_distribution():
    """Sample current distribution with slight drift."""
    return np.array([0.12, 0.14, 0.22, 0.22, 0.14, 0.11, 0.05])


@pytest.fixture
def drifted_distribution():
    """Sample distribution with significant drift."""
    return np.array([0.05, 0.1, 0.15, 0.3, 0.2, 0.15, 0.05])


class TestPSICalculation:
    """Test Population Stability Index calculation."""

    def test_psi_identical_distributions_returns_zero(
        self, sample_baseline_distribution
    ):
        """Test that identical distributions return PSI of 0."""
        from app.monitoring import calculate_psi

        psi = calculate_psi(sample_baseline_distribution, sample_baseline_distribution)
        assert psi == pytest.approx(0.0, abs=1e-10)

    def test_psi_slight_drift_returns_small_value(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that slight drift returns small PSI value."""
        from app.monitoring import calculate_psi

        psi = calculate_psi(sample_baseline_distribution, sample_current_distribution)
        # Slight drift should be < 0.1 (green zone)
        assert 0 < psi < 0.1

    def test_psi_significant_drift_returns_large_value(
        self, sample_baseline_distribution, drifted_distribution
    ):
        """Test that significant drift returns larger PSI value."""
        from app.monitoring import calculate_psi

        psi = calculate_psi(sample_baseline_distribution, drifted_distribution)
        # Significant drift should be noticeable
        assert psi > 0.05

    def test_psi_handles_zero_bins_gracefully(self):
        """Test that PSI calculation handles zero probabilities."""
        from app.monitoring import calculate_psi

        baseline = np.array([0.2, 0.3, 0.3, 0.2, 0.0])  # Has a zero
        current = np.array([0.15, 0.35, 0.25, 0.2, 0.05])

        # Should not raise an error
        psi = calculate_psi(baseline, current)
        assert isinstance(psi, float)
        assert psi >= 0

    def test_psi_requires_same_length_distributions(self):
        """Test that PSI raises error for mismatched distribution lengths."""
        from app.monitoring import calculate_psi

        baseline = np.array([0.3, 0.4, 0.3])
        current = np.array([0.25, 0.25, 0.25, 0.25])

        with pytest.raises(ValueError, match="same length"):
            calculate_psi(baseline, current)


class TestDriftDetection:
    """Test drift detection functionality."""

    def test_detect_drift_returns_status(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that detect_drift returns a status."""
        from app.monitoring import detect_drift

        result = detect_drift(sample_baseline_distribution, sample_current_distribution)

        assert "status" in result
        assert result["status"] in ["green", "yellow", "red"]

    def test_detect_drift_returns_psi_value(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that detect_drift returns the PSI value."""
        from app.monitoring import detect_drift

        result = detect_drift(sample_baseline_distribution, sample_current_distribution)

        assert "psi" in result
        assert isinstance(result["psi"], float)

    def test_detect_drift_green_for_low_psi(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that low PSI returns green status."""
        from app.monitoring import detect_drift

        result = detect_drift(sample_baseline_distribution, sample_current_distribution)

        # Slight drift should be green
        assert result["status"] == "green"

    def test_detect_drift_custom_thresholds(self, sample_baseline_distribution):
        """Test that custom thresholds can be provided."""
        from app.monitoring import detect_drift

        # Use very low thresholds to trigger yellow/red
        result = detect_drift(
            sample_baseline_distribution,
            sample_baseline_distribution,
            yellow_threshold=0.001,
            red_threshold=0.002,
        )

        # Identical distributions should still be green
        assert result["status"] == "green"


class TestBaselineManagement:
    """Test baseline distribution management."""

    def test_save_baseline_creates_file(self, tmp_path, sample_baseline_distribution):
        """Test that save_baseline creates a baseline file."""
        from app.monitoring import save_baseline

        baseline_path = tmp_path / "baseline.json"
        save_baseline(
            sample_baseline_distribution, baseline_path, metadata={"version": "1.0"}
        )

        assert baseline_path.exists()

    def test_save_baseline_stores_distribution(
        self, tmp_path, sample_baseline_distribution
    ):
        """Test that save_baseline stores the distribution correctly."""
        from app.monitoring import load_baseline, save_baseline

        baseline_path = tmp_path / "baseline.json"
        save_baseline(sample_baseline_distribution, baseline_path)

        loaded = load_baseline(baseline_path)
        np.testing.assert_array_almost_equal(
            loaded["distribution"], sample_baseline_distribution
        )

    def test_load_baseline_returns_metadata(
        self, tmp_path, sample_baseline_distribution
    ):
        """Test that load_baseline returns metadata."""
        from app.monitoring import load_baseline, save_baseline

        baseline_path = tmp_path / "baseline.json"
        save_baseline(
            sample_baseline_distribution,
            baseline_path,
            metadata={"model_version": "v2", "n_samples": 1000},
        )

        loaded = load_baseline(baseline_path)
        assert loaded["metadata"]["model_version"] == "v2"
        assert loaded["metadata"]["n_samples"] == 1000

    def test_load_baseline_handles_missing_file(self, tmp_path):
        """Test that load_baseline handles missing files gracefully."""
        from app.monitoring import load_baseline

        missing_path = tmp_path / "nonexistent.json"

        result = load_baseline(missing_path)
        assert result is None


class TestPredictionDistribution:
    """Test prediction distribution calculation."""

    def test_compute_prediction_distribution(self):
        """Test computing distribution from predictions."""
        from app.monitoring import compute_prediction_distribution

        predictions = [
            "Data Science",
            "Web Developer",
            "Data Science",
            "HR",
            "Data Science",
        ]
        categories = ["Data Science", "Web Developer", "HR", "Other"]

        dist = compute_prediction_distribution(predictions, categories)

        assert len(dist) == len(categories)
        assert dist[0] == pytest.approx(0.6, abs=0.01)  # 3/5 = 0.6 for Data Science
        assert sum(dist) == pytest.approx(1.0, abs=0.01)

    def test_compute_prediction_distribution_handles_empty(self):
        """An empty window cannot supply an observed distribution."""
        from app.monitoring import compute_prediction_distribution

        predictions = []
        categories = ["A", "B", "C"]

        with pytest.raises(ValueError, match="No predictions"):
            compute_prediction_distribution(predictions, categories)


class TestMonitoringReport:
    """Test drift monitoring report generation."""

    def test_generate_report_includes_timestamp(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that report includes timestamp."""
        from app.monitoring import generate_drift_report

        report = generate_drift_report(
            baseline=sample_baseline_distribution,
            current=sample_current_distribution,
        )

        assert "timestamp" in report

    def test_generate_report_includes_all_fields(
        self, sample_baseline_distribution, sample_current_distribution
    ):
        """Test that report includes all required fields."""
        from app.monitoring import generate_drift_report

        report = generate_drift_report(
            baseline=sample_baseline_distribution,
            current=sample_current_distribution,
        )

        required_fields = [
            "timestamp",
            "psi",
            "status",
            "threshold_yellow",
            "threshold_red",
        ]
        for field in required_fields:
            assert field in report, f"Missing field: {field}"
