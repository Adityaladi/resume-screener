"""
utils/mlflow_utils.py
---------------------
MLflow utilities for AI Resume Screener experiment tracking.

Provides centralized MLflow configuration and helper functions for:
    - Experiment setup and configuration
    - Model parameter and metric logging
    - Artifact tracking
    - Graceful fallback when MLflow is unavailable

Configuration via environment variables:
    MLFLOW_TRACKING_URI    - MLflow tracking server URL (default: ./mlruns)
    MLFLOW_EXPERIMENT_NAME - Default experiment name (default: ai-resume-screener)
"""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, Optional

# Configure logger
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# MLFLOW AVAILABILITY CHECK
# ═══════════════════════════════════════════════════════════════════════════════

try:
    import mlflow
    import mlflow.sklearn

    _MLFLOW_AVAILABLE = True
    logger.debug("MLflow is available")
except ImportError:
    _MLFLOW_AVAILABLE = False
    mlflow = None
    logger.warning("MLflow not installed - tracking functions will be no-ops")


def is_mlflow_available() -> bool:
    """
    Check if MLflow is available for use.

    Returns:
        True if MLflow is installed and importable, False otherwise.
    """
    return _MLFLOW_AVAILABLE


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════


class MLflowConfig:
    """MLflow configuration loaded from environment variables."""

    TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    EXPERIMENT_NAME: str = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME", "ai-resume-screener"
    )
    ARTIFACT_LOCATION: Optional[str] = os.environ.get("MLFLOW_ARTIFACT_LOCATION")


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT SETUP
# ═══════════════════════════════════════════════════════════════════════════════


def setup_experiment(
    experiment_name: Optional[str] = None,
    tracking_uri: Optional[str] = None,
) -> Optional[str]:
    """
    Set up MLflow experiment with proper configuration.

    Args:
        experiment_name: Name of the experiment (defaults to MLflowConfig.EXPERIMENT_NAME)
        tracking_uri: MLflow tracking URI (defaults to MLflowConfig.TRACKING_URI)

    Returns:
        Experiment ID if successful, None if MLflow unavailable
    """
    if not _MLFLOW_AVAILABLE:
        logger.warning("MLflow unavailable - skipping experiment setup")
        return None

    uri = tracking_uri or MLflowConfig.TRACKING_URI
    name = experiment_name or MLflowConfig.EXPERIMENT_NAME

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(name)

    logger.info("MLflow experiment configured")

    # Get and return experiment ID
    experiment = mlflow.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else None


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOGGING
# ═══════════════════════════════════════════════════════════════════════════════


def log_model_params(params: Dict[str, Any]) -> None:
    """
    Log model parameters to MLflow.

    Args:
        params: Dictionary of parameter names to values
    """
    if not _MLFLOW_AVAILABLE:
        return

    try:
        mlflow.log_params(params)
        logger.debug(f"Logged {len(params)} parameters to MLflow")
    except Exception:
        logger.warning("Failed to log parameters to MLflow")


def log_model_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    Log model metrics to MLflow.

    Args:
        metrics: Dictionary of metric names to values
        step: Optional step number for time-series metrics
    """
    if not _MLFLOW_AVAILABLE:
        return

    try:
        mlflow.log_metrics(metrics, step=step)
        logger.debug(f"Logged {len(metrics)} metrics to MLflow")
    except Exception:
        logger.warning("Failed to log metrics to MLflow")


def log_training_metadata(
    embedding_model: str,
    n_samples: int,
    n_categories: int,
    test_size: float,
    **extra_params: Any,
) -> None:
    """
    Log training metadata as MLflow parameters.

    Args:
        embedding_model: Name of the embedding model used
        n_samples: Total number of training samples
        n_categories: Number of categories/classes
        test_size: Test split ratio
        **extra_params: Additional parameters to log
    """
    if not _MLFLOW_AVAILABLE:
        return

    params = {
        "embedding_model": embedding_model,
        "n_samples": n_samples,
        "n_categories": n_categories,
        "test_size": test_size,
        **extra_params,
    }

    log_model_params(params)


# ═══════════════════════════════════════════════════════════════════════════════
# ARTIFACT LOGGING
# ═══════════════════════════════════════════════════════════════════════════════


def log_artifact_safely(artifact_path: str, artifact_dir: Optional[str] = None) -> bool:
    """
    Log an artifact to MLflow, handling missing files gracefully.

    Args:
        artifact_path: Path to the artifact file
        artifact_dir: Optional subdirectory in the artifact store

    Returns:
        True if artifact was logged successfully, False otherwise
    """
    if not _MLFLOW_AVAILABLE:
        return False

    path = Path(artifact_path)
    if not path.exists():
        logger.warning("Artifact not found")
        return False

    try:
        if artifact_dir:
            mlflow.log_artifact(str(path), artifact_dir)
        else:
            mlflow.log_artifact(str(path))
        logger.debug("Logged artifact")
        return True
    except Exception:
        logger.warning("Failed to log artifact")
        return False


def log_model_artifact(
    model: Any,
    artifact_path: str,
    registered_model_name: Optional[str] = None,
) -> Optional[str]:
    """
    Log a scikit-learn model to MLflow.

    Args:
        model: The sklearn model to log
        artifact_path: Path within the artifact store
        registered_model_name: Optional name for model registry

    Returns:
        Model URI if successful, None otherwise
    """
    if not _MLFLOW_AVAILABLE:
        return None

    try:
        model_info = mlflow.sklearn.log_model(
            model,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
        )
        logger.info("Model logged to MLflow")
        return model_info.model_uri
    except Exception:
        logger.warning("Failed to log model to MLflow")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# RUN CONTEXT
# ═══════════════════════════════════════════════════════════════════════════════


@contextmanager
def run_context(
    run_name: str,
    nested: bool = False,
    tags: Optional[Dict[str, str]] = None,
) -> Generator[Optional[Any], None, None]:
    """
    Context manager for MLflow runs with graceful fallback.

    Args:
        run_name: Name for the MLflow run
        nested: Whether this is a nested run
        tags: Optional tags for the run

    Yields:
        MLflow run object if available, None otherwise

    Example:
        with run_context("training_run") as run:
            # Training code here
            log_model_params({"C": 5})
            log_model_metrics({"accuracy": 0.92})
    """
    if not _MLFLOW_AVAILABLE:
        logger.debug("MLflow unavailable; tracking disabled")
        yield None
        return

    try:
        active = mlflow.start_run(run_name=run_name, nested=nested, tags=tags)
    except Exception:
        logger.warning("MLflow run could not start; tracking disabled")
        yield None
        return
    # Exceptions from the caller must propagate through the tracking context.
    with active as run:
        yield run


# ═══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════


def log_classification_metrics(
    accuracy: float,
    precision_macro: float,
    recall_macro: float,
    f1_macro: float,
    f1_weighted: float,
    prefix: str = "",
) -> None:
    """
    Log standard classification metrics to MLflow.

    Args:
        accuracy: Model accuracy
        precision_macro: Macro-averaged precision
        recall_macro: Macro-averaged recall
        f1_macro: Macro-averaged F1 score
        f1_weighted: Weighted-averaged F1 score
        prefix: Optional prefix for metric names (e.g., "cv_", "test_")
    """
    metrics = {
        f"{prefix}accuracy": accuracy,
        f"{prefix}precision_macro": precision_macro,
        f"{prefix}recall_macro": recall_macro,
        f"{prefix}f1_macro": f1_macro,
        f"{prefix}f1_weighted": f1_weighted,
    }
    log_model_metrics(metrics)


def get_active_run_id() -> Optional[str]:
    """
    Get the ID of the currently active MLflow run.

    Returns:
        Run ID string if a run is active, None otherwise
    """
    if not _MLFLOW_AVAILABLE:
        return None

    run = mlflow.active_run()
    return run.info.run_id if run else None
