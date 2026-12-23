"""
tests/test_check_drift_script.py
---------------------------------
Tests for the scripts/check_drift.py CLI tool.

Covers:
    - Loading baseline and computing drift
    - JSON output format
    - Exit codes for different drift levels
    - Error handling when baseline missing
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.categories import VALID_CATEGORIES
from utils.runtime_assets import PAIR


@pytest.fixture
def baseline_file(tmp_path):
    """Create a temporary baseline file for testing."""
    n_categories = len(VALID_CATEGORIES)
    baseline_dist = np.ones(n_categories) / n_categories

    baseline_data = {
        "distribution": baseline_dist.tolist(),
        "created_at": "2026-03-23T12:00:00+00:00",
        "metadata": {
            "artifact_sha256": PAIR["classifier.pkl"]["sha256"],
            "categories": VALID_CATEGORIES,
        },
    }

    baseline_path = tmp_path / "baseline.json"
    with open(baseline_path, "w") as f:
        json.dump(baseline_data, f)

    return baseline_path


@pytest.fixture
def predictions_file(tmp_path):
    """Create a temporary predictions file for testing."""
    # Create predictions that match baseline distribution (no drift)
    predictions = []
    for cat in VALID_CATEGORIES:
        predictions.extend([cat] * 10)

    predictions_path = tmp_path / "predictions.json"
    with open(predictions_path, "w") as f:
        json.dump({"predictions": predictions}, f)

    return predictions_path


@pytest.fixture
def drifted_predictions_file(tmp_path):
    """Create predictions file with significant drift."""
    # Heavily skewed predictions (all IT)
    predictions = ["TECHNOLOGY"] * 240

    predictions_path = tmp_path / "drifted_predictions.json"
    with open(predictions_path, "w") as f:
        json.dump({"predictions": predictions}, f)

    return predictions_path


class TestCheckDriftCLI:
    """Test the check_drift.py CLI tool."""

    def test_script_runs_without_error(self, baseline_file, predictions_file):
        """Test that script runs successfully with valid inputs."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--baseline",
                str(baseline_file),
                "--predictions",
                str(predictions_file),
            ],
            capture_output=True,
            text=True,
        )
        # Should exit 0 (green) or produce valid output
        assert result.returncode in [0, 1, 2]

    def test_json_output_format(self, baseline_file, predictions_file):
        """Test that --json flag produces valid JSON output."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--baseline",
                str(baseline_file),
                "--predictions",
                str(predictions_file),
                "--json",
            ],
            capture_output=True,
            text=True,
        )

        # Parse JSON output
        output = json.loads(result.stdout)
        assert "status" in output
        assert "psi" in output
        assert output["status"] in ["green", "yellow", "red"]

    def test_exit_code_green_for_no_drift(self, baseline_file, predictions_file):
        """Test exit code 0 when no significant drift."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--baseline",
                str(baseline_file),
                "--predictions",
                str(predictions_file),
            ],
            capture_output=True,
            text=True,
        )
        # Exit 0 = green (no drift)
        assert result.returncode == 0

    def test_exit_code_nonzero_for_drift(self, baseline_file, drifted_predictions_file):
        """Test exit code > 0 when drift detected."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--baseline",
                str(baseline_file),
                "--predictions",
                str(drifted_predictions_file),
            ],
            capture_output=True,
            text=True,
        )
        # Exit 1 = yellow, Exit 2 = red
        assert result.returncode == 2

    @pytest.mark.parametrize("bad", ["unknown", "empty", "order", "digest", "override"])
    def test_unavailable(self, baseline_file, predictions_file, bad):
        args = []
        if bad in ("unknown", "empty"):
            predictions_file.write_text('["HR"]' if bad == "unknown" else "[]")
        elif bad == "override":
            args = ["--categories", *reversed(VALID_CATEGORIES)]
        else:
            data = json.loads(baseline_file.read_text())
            if bad == "order":
                data["metadata"]["categories"].reverse()
            else:
                data["metadata"]["artifact_sha256"] = "0" * 64
            baseline_file.write_text(json.dumps(data))
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts/check_drift.py"),
                "--baseline",
                str(baseline_file),
                "--predictions",
                str(predictions_file),
                "--json",
                *args,
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 3
        report = json.loads(result.stdout)
        assert report["status"] == "unavailable" and "psi" not in report
        if bad == "unknown":
            assert "Unknown" in report["message"]

    def test_missing_baseline_error(self, predictions_file):
        """Test error when baseline file doesn't exist."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--baseline",
                "/nonexistent/baseline.json",
                "--predictions",
                str(predictions_file),
            ],
            capture_output=True,
            text=True,
        )
        # Should fail with error code
        assert result.returncode != 0

    def test_help_flag(self):
        """Test --help flag shows usage."""
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "check_drift.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "baseline" in result.stdout.lower()
        assert "predictions" in result.stdout.lower()
