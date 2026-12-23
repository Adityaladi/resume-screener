"""
app/monitoring.py
-----------------
Production drift monitoring for AI Resume Screener.

Features:
    - Population Stability Index (PSI) calculation
    - Distribution drift detection with alert thresholds
    - Baseline management (save/load)
    - Prediction distribution tracking

Drift Status Levels:
    - green:  PSI < 0.1  (No significant drift)
    - yellow: PSI 0.1-0.2 (Moderate drift, investigate)
    - red:    PSI > 0.2   (Significant drift, retrain model)

Reference:
    PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)
"""

import json
import logging
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Union

import numpy as np

from config.categories import ARTIFACT_SHA256, VALID_CATEGORIES

# Configure logger
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_YELLOW_THRESHOLD = 0.1  # Moderate drift
DEFAULT_RED_THRESHOLD = 0.2  # Significant drift
EPSILON = 1e-10  # Small value to avoid log(0)


# ═══════════════════════════════════════════════════════════════════════════════
# PSI CALCULATION
# ═══════════════════════════════════════════════════════════════════════════════


def calculate_psi(
    baseline: np.ndarray,
    current: np.ndarray,
    epsilon: float = EPSILON,
) -> float:
    """
    Calculate Population Stability Index (PSI) between two distributions.

    PSI measures how much a distribution has shifted from a baseline.
    Formula: PSI = Σ (P_current - P_baseline) × ln(P_current / P_baseline)

    Args:
        baseline: Baseline probability distribution (must sum to 1)
        current: Current probability distribution (must sum to 1)
        epsilon: Small value to avoid log(0) for zero bins

    Returns:
        PSI value (float). Higher values indicate more drift.
            PSI < 0.1:  No significant drift
            0.1 ≤ PSI < 0.2: Moderate drift
            PSI ≥ 0.2: Significant drift

    Raises:
        ValueError: If distributions have different lengths
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)

    if len(baseline) != len(current):
        raise ValueError(
            f"Distributions must have same length. "
            f"Got baseline={len(baseline)}, current={len(current)}"
        )

    # Add epsilon to avoid log(0) and division by zero
    baseline = np.clip(baseline, epsilon, 1.0)
    current = np.clip(current, epsilon, 1.0)

    # Normalize to ensure they sum to 1
    baseline = baseline / baseline.sum()
    current = current / current.sum()

    # PSI formula: Σ (current - baseline) × ln(current / baseline)
    psi = np.sum((current - baseline) * np.log(current / baseline))

    return float(psi)


# ═══════════════════════════════════════════════════════════════════════════════
# DRIFT DETECTION
# ═══════════════════════════════════════════════════════════════════════════════


def detect_drift(
    baseline: np.ndarray,
    current: np.ndarray,
    yellow_threshold: float = DEFAULT_YELLOW_THRESHOLD,
    red_threshold: float = DEFAULT_RED_THRESHOLD,
) -> Dict[str, Any]:
    """
    Detect drift between baseline and current distributions.

    Args:
        baseline: Baseline probability distribution
        current: Current probability distribution
        yellow_threshold: PSI threshold for moderate drift warning
        red_threshold: PSI threshold for significant drift alert

    Returns:
        Dictionary with:
            - status: "green", "yellow", or "red"
            - psi: Calculated PSI value
            - message: Human-readable status message
    """
    psi = calculate_psi(baseline, current)

    if psi >= red_threshold:
        status = "red"
        message = f"Significant drift detected (PSI={psi:.4f} >= {red_threshold}). Investigate."
    elif psi >= yellow_threshold:
        status = "yellow"
        message = f"Moderate drift detected (PSI={psi:.4f} >= {yellow_threshold}). Monitor closely."
    else:
        status = "green"
        message = f"No significant drift (PSI={psi:.4f} < {yellow_threshold})"

    return {
        "status": status,
        "psi": psi,
        "message": message,
        "thresholds": {"yellow": yellow_threshold, "red": red_threshold},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# BASELINE MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════


def save_baseline(
    distribution: np.ndarray,
    path: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save baseline distribution to a JSON file.

    Args:
        distribution: Probability distribution to save
        path: Path to save the baseline file
        metadata: Optional metadata (model version, timestamp, etc.)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    baseline_data = {
        "distribution": list(distribution),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
    }

    with open(path, "w") as f:
        json.dump(baseline_data, f, indent=2)

    logger.info(f"Baseline saved to {path}")


def load_baseline(path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """
    Load baseline distribution from a JSON file.

    Args:
        path: Path to the baseline file

    Returns:
        Dictionary with 'distribution' (np.ndarray), 'created_at', and 'metadata',
        or None if file doesn't exist
    """
    path = Path(path)

    if not path.exists():
        return None

    with open(path, "r") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("distribution"), list):
        raise ValueError("Invalid baseline format")
    return {
        "distribution": np.array(data["distribution"]),
        "created_at": data.get("created_at"),
        "metadata": data.get("metadata", {}),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════════


def compute_prediction_distribution(
    predictions: List[str],
    categories: List[str],
) -> np.ndarray:
    """
    Compute probability distribution from a list of predictions.

    Args:
        predictions: List of predicted category labels
        categories: List of all possible categories (defines bin order)

    Returns:
        Probability distribution as numpy array (sums to 1)
    """
    if not predictions:
        raise ValueError("No predictions to analyze")

    # Count predictions for each category
    counts = {cat: 0 for cat in categories}
    for pred in predictions:
        if not isinstance(pred, str) or pred not in counts:
            raise ValueError("Unknown prediction label")
        counts[pred] += 1

    # Convert to probability distribution
    total = len(predictions)
    distribution = np.array([counts[cat] / total for cat in categories])

    return distribution


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════════════════


def generate_drift_report(
    baseline: np.ndarray,
    current: np.ndarray,
    yellow_threshold: float = DEFAULT_YELLOW_THRESHOLD,
    red_threshold: float = DEFAULT_RED_THRESHOLD,
    categories: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Generate a comprehensive drift monitoring report.

    Args:
        baseline: Baseline probability distribution
        current: Current probability distribution
        yellow_threshold: PSI threshold for moderate drift
        red_threshold: PSI threshold for significant drift
        categories: Optional list of category names for the report

    Returns:
        Dictionary with complete drift report
    """
    drift_result = detect_drift(baseline, current, yellow_threshold, red_threshold)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "psi": drift_result["psi"],
        "status": drift_result["status"],
        "message": drift_result["message"],
        "threshold_yellow": yellow_threshold,
        "threshold_red": red_threshold,
        "baseline_distribution": list(baseline),
        "current_distribution": list(current),
    }

    if categories:
        report["categories"] = categories

    return report


# ═══════════════════════════════════════════════════════════════════════════════
# MONITORING CONTEXT
# ═══════════════════════════════════════════════════════════════════════════════


class DriftMonitor:
    """
    Drift monitoring context for tracking predictions over time.

    Example:
        monitor = DriftMonitor(categories=VALID_CATEGORIES)
        monitor.load_baseline("baseline.json")

        for prediction in new_predictions:
            monitor.record_prediction(prediction)

        report = monitor.check_drift()
        if report["status"] == "red":
            alert_team(report)
    """

    def __init__(
        self,
        categories: List[str],
        yellow_threshold: float = DEFAULT_YELLOW_THRESHOLD,
        red_threshold: float = DEFAULT_RED_THRESHOLD,
        *,
        runtime_labels: Callable[[], list[str]] | None = None,
        window: int | None = None,
    ):
        """
        Initialize drift monitor.

        Args:
            categories: List of all possible prediction categories
            yellow_threshold: PSI threshold for moderate drift
            red_threshold: PSI threshold for significant drift
        """
        if categories != VALID_CATEGORIES:
            raise ValueError("Categories must match the model label order")
        self._labels = list(categories)
        self._runtime_labels = runtime_labels
        self._observations = deque(maxlen=window)
        self._observation_lock = Lock()
        self._report_lock = Lock()
        self.yellow_threshold = yellow_threshold
        self.red_threshold = red_threshold
        self.baseline: Optional[np.ndarray] = None

    @property
    def categories(self) -> list[str]:
        labels = self._runtime_labels() if self._runtime_labels else self._labels
        if labels != self._labels:
            raise ValueError("Unexpected runtime label order")
        return labels.copy()

    @property
    def predictions(self) -> list[str]:
        with self._observation_lock:
            return list(self._observations)

    def load_baseline(self, path: Union[str, Path]) -> bool:
        """
        Load baseline distribution from file.

        Returns:
            True if baseline loaded successfully, False otherwise
        """
        self.baseline = None
        result = load_baseline(path)
        if result is None:
            return False
        metadata = result["metadata"]
        dist = result["distribution"]
        if (
            not isinstance(metadata, dict)
            or metadata.get("artifact_sha256") != ARTIFACT_SHA256
            or metadata.get("categories") != self.categories
            or dist.shape != (len(self.categories),)
            or dist.dtype.kind not in "iuf"
            or not np.isfinite(dist).all()
            or (dist < 0).any()
            or (dist > 1).any()
            or not np.isclose(dist.sum(), 1.0, rtol=0, atol=1e-8)
        ):
            raise ValueError("Invalid or incompatible baseline")
        self.baseline = dist
        return True

    def report_for(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Revalidate each file snapshot, including replacements and removals."""
        with self._report_lock:
            if not self.load_baseline(path):
                raise ValueError("Missing baseline")
            return self.check_drift()

    def save_current_as_baseline(
        self,
        path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save current prediction distribution as new baseline."""
        observations = self.predictions
        if not observations:
            raise ValueError("No predictions recorded. Cannot save baseline.")

        distribution = compute_prediction_distribution(observations, self.categories)
        save_baseline(
            distribution,
            path,
            {
                **(metadata or {}),
                "artifact_sha256": ARTIFACT_SHA256,
                "categories": self.categories,
            },
        )

    def record_prediction(self, prediction: str) -> None:
        """Record a single prediction."""
        self.record_predictions([prediction])

    def record_predictions(self, predictions: List[str]) -> None:
        """Record multiple predictions."""
        categories = self.categories
        if any(not isinstance(p, str) or p not in categories for p in predictions):
            raise ValueError("Unknown prediction label")
        with self._observation_lock:
            self._observations.extend(predictions)

    def clear_predictions(self) -> None:
        """Clear recorded predictions."""
        with self._observation_lock:
            self._observations.clear()

    def check_drift(self) -> Dict[str, Any]:
        """
        Check for drift between baseline and current predictions.

        Returns:
            Drift report dictionary

        Raises:
            ValueError: If no baseline is loaded
        """
        if self.baseline is None:
            raise ValueError("No baseline loaded. Call load_baseline() first.")

        predictions = self.predictions
        if not predictions:
            return {
                "status": "unavailable",
                "message": "No predictions to analyze",
                "n_predictions": 0,
            }

        current = compute_prediction_distribution(predictions, self.categories)

        report = generate_drift_report(
            self.baseline,
            current,
            self.yellow_threshold,
            self.red_threshold,
            self.categories,
        )
        report["n_predictions"] = len(predictions)

        return report
