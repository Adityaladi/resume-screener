"""
tests/test_mlflow_utils.py
--------------------------
Tests for MLflow utilities module.

Covers:
    - MLflow configuration loading
    - Experiment setup
    - Model logging helpers
    - Artifact tracking utilities
"""

import os
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def mlflow_env(monkeypatch):
    """Set up MLflow environment variables for testing."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-experiment")


@pytest.fixture
def mock_mlflow_available():
    """Fixture to mock MLflow as available and patch the module."""
    with patch("utils.mlflow_utils._MLFLOW_AVAILABLE", True):
        with patch("utils.mlflow_utils.mlflow") as mock_mlflow:
            # Configure mock to be truthy
            mock_mlflow.start_run.return_value.__enter__ = MagicMock(
                return_value=MagicMock(info=MagicMock(run_id="test-run-id"))
            )
            mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
            mock_mlflow.get_experiment_by_name.return_value = MagicMock(
                experiment_id="test-exp-id"
            )
            yield mock_mlflow


class TestMLflowConfig:
    """Test MLflow configuration loading."""

    def test_config_loads_from_env(self, mlflow_env):
        """Test that MLflowConfig loads values from environment."""
        # Reload to pick up env changes
        import importlib

        import utils.mlflow_utils as mlflow_module

        importlib.reload(mlflow_module)

        assert mlflow_module.MLflowConfig.TRACKING_URI == "http://localhost:5000"
        assert mlflow_module.MLflowConfig.EXPERIMENT_NAME == "test-experiment"

    def test_config_has_default_values(self, monkeypatch):
        """Test that MLflowConfig has sensible defaults."""
        # Clear environment variables
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)

        # Need to reload the module to pick up new env
        import importlib

        import utils.mlflow_utils as mlflow_module

        importlib.reload(mlflow_module)

        # Defaults should be set
        assert mlflow_module.MLflowConfig.TRACKING_URI is not None
        assert mlflow_module.MLflowConfig.EXPERIMENT_NAME is not None


class TestMLflowAvailability:
    """Test MLflow availability detection."""

    def test_is_mlflow_available_returns_bool(self):
        """Test that is_mlflow_available returns a boolean."""
        from utils.mlflow_utils import is_mlflow_available

        result = is_mlflow_available()
        assert isinstance(result, bool)


class TestExperimentSetup:
    """Test MLflow experiment setup."""

    def test_setup_experiment_sets_tracking_uri(
        self, mock_mlflow_available, mlflow_env
    ):
        """Test that setup_experiment configures tracking URI."""
        from utils.mlflow_utils import setup_experiment

        setup_experiment("test-experiment")

        mock_mlflow_available.set_tracking_uri.assert_called_once()

    def test_setup_experiment_creates_experiment(
        self, mock_mlflow_available, mlflow_env
    ):
        """Test that setup_experiment creates/sets experiment."""
        from utils.mlflow_utils import setup_experiment

        setup_experiment("my-experiment")

        mock_mlflow_available.set_experiment.assert_called_with("my-experiment")

    def test_setup_experiment_returns_experiment_id(self, mock_mlflow_available):
        """Test that setup_experiment returns experiment ID."""
        from utils.mlflow_utils import setup_experiment

        result = setup_experiment("test-experiment")

        assert result == "test-exp-id"


class TestModelLogging:
    """Test model logging utilities."""

    def test_log_model_params_logs_dict(self, mock_mlflow_available):
        """Test that log_model_params logs parameter dictionary."""
        from utils.mlflow_utils import log_model_params

        params = {"C": 5, "max_iter": 1000, "solver": "lbfgs"}
        log_model_params(params)

        mock_mlflow_available.log_params.assert_called_once_with(params)

    def test_log_model_metrics_logs_dict(self, mock_mlflow_available):
        """Test that log_model_metrics logs metrics dictionary."""
        from utils.mlflow_utils import log_model_metrics

        metrics = {"accuracy": 0.92, "f1_macro": 0.89}
        log_model_metrics(metrics)

        mock_mlflow_available.log_metrics.assert_called_once_with(metrics, step=None)

    def test_log_training_metadata_logs_dataset_info(self, mock_mlflow_available):
        """Test that log_training_metadata logs dataset information."""
        from utils.mlflow_utils import log_training_metadata

        log_training_metadata(
            embedding_model="all-mpnet-base-v2",
            n_samples=1000,
            n_categories=10,
            test_size=0.2,
        )

        mock_mlflow_available.log_params.assert_called()
        # Verify the params include expected keys
        call_args = mock_mlflow_available.log_params.call_args[0][0]
        assert call_args["embedding_model"] == "all-mpnet-base-v2"
        assert call_args["n_samples"] == 1000


class TestArtifactLogging:
    """Test artifact logging utilities."""

    def test_log_artifact_safely_handles_missing_file(self, mock_mlflow_available):
        """Test that log_artifact_safely handles missing files gracefully."""
        from utils.mlflow_utils import log_artifact_safely

        # Should not raise an error for missing file
        result = log_artifact_safely("/nonexistent/path.json")
        assert result is False
        mock_mlflow_available.log_artifact.assert_not_called()

    def test_log_artifact_safely_logs_existing_file(
        self, mock_mlflow_available, tmp_path
    ):
        """Test that log_artifact_safely logs existing files."""
        from utils.mlflow_utils import log_artifact_safely

        # Create a temporary file
        test_file = tmp_path / "test.json"
        test_file.write_text('{"test": "data"}')

        result = log_artifact_safely(str(test_file))

        assert result is True
        mock_mlflow_available.log_artifact.assert_called_once_with(str(test_file))


class TestRunContext:
    """Test MLflow run context manager."""

    def test_body_failure_propagates(self, mock_mlflow_available):
        from utils.mlflow_utils import run_context

        with pytest.raises(ValueError, match="body failed"):
            with run_context("test"):
                raise ValueError("body failed")

    def test_start_failure_redacted(self, mock_mlflow_available, caplog):
        from utils.mlflow_utils import run_context

        mock_mlflow_available.start_run.side_effect = RuntimeError("private-marker")
        with run_context("test") as run:
            assert run is None
        assert "private-marker" not in caplog.text

    def test_tracking_errors_redacted(self, mock_mlflow_available, caplog, tmp_path):
        from utils import mlflow_utils as tracking

        artifact = tmp_path / "private-marker"
        artifact.write_text("synthetic")
        for operation in (
            mock_mlflow_available.log_params,
            mock_mlflow_available.log_metrics,
            mock_mlflow_available.log_artifact,
            mock_mlflow_available.sklearn.log_model,
        ):
            operation.side_effect = RuntimeError("private-marker")
        tracking.log_model_params({"a": 1})
        tracking.log_model_metrics({"b": 2})
        assert not tracking.log_artifact_safely(str(artifact), "demo")
        assert tracking.log_model_artifact(object(), "demo") is None
        assert "private-marker" not in caplog.text
        assert caplog.text.count("Failed to log") == 4

    def test_run_context_starts_and_ends_run(self, mock_mlflow_available):
        """Test that run_context properly manages MLflow run lifecycle."""
        from utils.mlflow_utils import run_context

        with run_context("test-run"):
            pass

        mock_mlflow_available.start_run.assert_called()

    def test_run_context_with_nested_flag(self, mock_mlflow_available):
        """Test that run_context supports nested runs."""
        from utils.mlflow_utils import run_context

        with run_context("nested-run", nested=True):
            pass

        mock_mlflow_available.start_run.assert_called_with(
            run_name="nested-run", nested=True, tags=None
        )

    def test_run_context_yields_run_object(self, mock_mlflow_available):
        """Test that run_context yields the run object."""
        from utils.mlflow_utils import run_context

        with run_context("test-run") as run:
            # The mock returns a MagicMock with run_id
            assert run is not None


class TestFallbackBehavior:
    """Test graceful fallback when MLflow is unavailable."""

    def test_functions_work_when_mlflow_unavailable(self):
        """Test that all functions work gracefully when MLflow is not available."""
        with patch("utils.mlflow_utils._MLFLOW_AVAILABLE", False):
            from utils.mlflow_utils import (
                log_artifact_safely,
                log_model_metrics,
                log_model_params,
                run_context,
                setup_experiment,
            )

            # These should not raise errors when MLflow is unavailable
            log_model_params({"test": "param"})  # Should be no-op
            log_model_metrics({"test": 0.5})  # Should be no-op
            result = log_artifact_safely("/fake/path")  # Should return False
            assert result is False

            exp_id = setup_experiment("test")  # Should return None
            assert exp_id is None

            # Run context should work as no-op
            with run_context("test") as run:
                assert run is None


class TestClassificationMetrics:
    """Test classification metrics logging helper."""

    def test_log_classification_metrics(self, mock_mlflow_available):
        """Test that log_classification_metrics logs all metrics."""
        from utils.mlflow_utils import log_classification_metrics

        log_classification_metrics(
            accuracy=0.92,
            precision_macro=0.89,
            recall_macro=0.88,
            f1_macro=0.885,
            f1_weighted=0.91,
            prefix="cv_",
        )

        mock_mlflow_available.log_metrics.assert_called()
        call_args = mock_mlflow_available.log_metrics.call_args[0][0]
        assert "cv_accuracy" in call_args
        assert call_args["cv_accuracy"] == 0.92
