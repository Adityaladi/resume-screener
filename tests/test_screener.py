"""
tests/test_screener.py
----------------------
Unit tests for utils/screener.py - Resume screening and classification.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestPredictRole:
    """Tests for predict_role function."""

    @patch("utils.screener._load_models")
    def test_predict_role_basic(
        self,
        mock_load_models,
        sample_resume_text,
    ):
        """Test basic predict_role functionality."""
        from utils.screener import predict_role

        # Setup mocks
        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])

        # Mock classifier with predict_proba
        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])
        mock_clf.predict.return_value = np.array([1])
        mock_clf.classes_ = np.arange(3)
        mock_clf.n_features_in_ = 384  # Match embedding dimension

        mock_enc = MagicMock()
        mock_enc.inverse_transform.return_value = ["SOFTWARE-ENGINEER"]

        mock_load_models.return_value = MagicMock(
            classifier=mock_clf, encoder=mock_enc, embedder=mock_st
        )
        result = predict_role(sample_resume_text)

        assert "predicted_role" in result
        assert "confidence" in result
        assert "top_3" in result

    def test_predict_role_empty_input_raises(self, empty_text):
        """Test that empty input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError, match="non-empty string"):
            predict_role(empty_text)

    def test_predict_role_none_input_raises(self):
        """Test that None input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError, match="non-empty string"):
            predict_role(None)

    def test_predict_role_non_string_raises(self):
        """Test that non-string input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError):
            predict_role(12345)

    @patch("utils.screener._load_models")
    def test_predict_role_low_confidence_warning(
        self, mock_load_models, sample_resume_text
    ):
        """Test that low confidence (<60%) triggers warning."""
        from utils.screener import predict_role

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])

        # Mock classifier with low confidence
        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.4, 0.35, 0.25]])  # <60%
        mock_clf.predict.return_value = np.array([0])
        mock_clf.classes_ = np.arange(3)
        mock_clf.n_features_in_ = 384  # Match embedding dimension

        mock_enc = MagicMock()
        mock_enc.inverse_transform.return_value = ["GENERAL"]

        mock_load_models.return_value = MagicMock(
            classifier=mock_clf, encoder=mock_enc, embedder=mock_st
        )
        result = predict_role(sample_resume_text)

        assert "warning" in result
        assert "Low confidence" in result["warning"]


class TestMatchScore:
    """Tests for match_score function."""

    @patch("utils.screener._load_models")
    def test_match_score_basic(
        self,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test basic match_score functionality."""
        from utils.screener import match_score

        mock_st = MagicMock()
        # Return two embeddings (resume and JD)
        mock_st.encode.return_value = np.array(
            [
                [0.5] * 384,  # Resume embedding
                [0.6] * 384,  # JD embedding
            ]
        )

        mock_load_models.return_value = MagicMock(
            classifier=MagicMock(), encoder=MagicMock(), embedder=mock_st
        )
        result = match_score(sample_resume_text, sample_job_description)

        assert "score" in result
        assert "matching_keywords" in result
        assert "missing_keywords" in result
        assert "recommendation" in result

    def test_match_score_empty_resume_raises(self, empty_text, sample_job_description):
        """Test that empty resume raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError, match="resume_text must be a non-empty string"):
            match_score(empty_text, sample_job_description)

    def test_match_score_empty_jd_raises(self, sample_resume_text, empty_text):
        """Test that empty job description raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(
            ValueError, match="job_description must be a non-empty string"
        ):
            match_score(sample_resume_text, empty_text)

    def test_match_score_none_resume_raises(self, sample_job_description):
        """Test that None resume raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError):
            match_score(None, sample_job_description)

    def test_match_score_none_jd_raises(self, sample_resume_text):
        """Test that None job description raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError):
            match_score(sample_resume_text, None)

    @patch("utils.screener._load_models")
    def test_match_score_strong_match_recommendation(
        self,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test strong match recommendation (>=80%)."""
        from utils.screener import match_score

        mock_st = MagicMock()
        # High similarity embeddings (normalized, so cosine ~= dot product)
        mock_st.encode.return_value = np.array(
            [
                [1.0] + [0.0] * 383,
                [1.0] + [0.0] * 383,  # Same direction = 100% similarity
            ]
        )

        mock_load_models.return_value = MagicMock(
            classifier=MagicMock(), encoder=MagicMock(), embedder=mock_st
        )
        result = match_score(sample_resume_text, sample_job_description)

        assert "Strong match" in result["recommendation"]

    @patch("utils.screener._load_models")
    def test_match_score_weak_match_recommendation(
        self,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test weak match recommendation (<60%)."""
        from utils.screener import match_score

        mock_st = MagicMock()
        # Orthogonal embeddings = 0% similarity
        mock_st.encode.return_value = np.array(
            [
                [1.0] + [0.0] * 383,
                [0.0] + [1.0] + [0.0] * 382,
            ]
        )

        mock_load_models.return_value = MagicMock(
            classifier=MagicMock(), encoder=MagicMock(), embedder=mock_st
        )
        result = match_score(sample_resume_text, sample_job_description)

        assert "Weak match" in result["recommendation"]


class TestModelsLoaded:
    """Tests for models_loaded function."""

    def test_models_loaded_returns_bool(self):
        """Test that models_loaded returns boolean."""
        from utils.screener import models_loaded

        result = models_loaded()
        assert isinstance(result, bool)

    @patch("utils.screener._runtime", None)
    def test_models_loaded_false_when_none(self):
        """Test models_loaded returns False when models are None."""
        from utils.screener import models_loaded

        result = models_loaded()
        assert result is False

    def test_models_loaded_true_when_loaded(self, tmp_path):
        """Only a runtime for the selected bundle counts as loaded."""
        from utils import screener

        runtime = screener.Runtime(tmp_path, MagicMock(), MagicMock(), MagicMock())
        with (
            patch.object(screener, "_runtime", runtime),
            patch.object(screener, "bundle_dir", return_value=tmp_path) as directory,
        ):
            assert screener.models_loaded() is True
            directory.return_value = tmp_path / "other"
            assert screener.models_loaded() is False


class TestLoadModels:
    """Tests for _load_models function."""

    def test_load_models_missing_classifier(self, tmp_path):
        """Test error when classifier file missing."""
        from utils.screener import _load_models

        with (
            patch("utils.screener.bundle_dir", return_value=tmp_path / "missing"),
            pytest.raises(RuntimeError, match="Model files not found"),
        ):
            _load_models()

    def test_load_models_reads_st_model_name(self, tmp_path):
        """Reject a classifier trained with a different embedding model."""
        from utils import screener

        clf = MagicMock(st_model_name_="all-MiniLM-L6-v2")
        with (
            patch.object(screener, "bundle_dir", return_value=tmp_path),
            patch.object(
                screener, "load_pair", return_value=(clf, MagicMock())
            ) as load,
            patch.object(screener, "_load_embedder") as embedder,
        ):
            with pytest.raises(RuntimeError, match="st_model_name_"):
                screener._load_models()
            load.assert_called_once_with(tmp_path)
            embedder.assert_not_called()
            assert screener._runtime is None


class TestGetStModel:
    """Tests for local embedder loading and runtime reuse."""

    @patch("utils.screener.SentenceTransformer")
    def test_get_st_model_lazy_load(self, mock_st_class, tmp_path):
        """Test that ST model is lazily loaded."""
        from utils import screener

        mock_st_class.assert_not_called()
        result = screener._load_embedder(tmp_path)
        mock_st_class.assert_called_once_with(
            str(tmp_path / "mpnet"),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )
        assert result is mock_st_class.return_value

    @patch("utils.screener.SentenceTransformer")
    def test_get_st_model_reuses_instance(self, mock_st_class, tmp_path):
        """Test that ST model is reused across calls."""
        from utils import screener

        mock_model = MagicMock()
        runtime = screener.Runtime(tmp_path, MagicMock(), MagicMock(), mock_model)
        with (
            patch.object(screener, "bundle_dir", return_value=tmp_path),
            patch.object(screener, "_build_runtime", return_value=runtime) as build,
        ):
            assert screener._load_models() is runtime
            assert screener._load_models().embedder is mock_model
            build.assert_called_once_with(tmp_path)
        mock_st_class.assert_not_called()


class TestKeywordAnalysis:
    """Tests for keyword gap analysis in match_score."""

    @patch("utils.screener._load_models")
    def test_matching_keywords_extracted(
        self,
        mock_load_models,
    ):
        """Test that matching keywords are correctly identified."""
        from utils.screener import match_score

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array(
            [
                [0.5] * 384,
                [0.5] * 384,
            ]
        )

        resume = "Python developer with AWS and Docker experience"
        jd = "Looking for Python developer with AWS skills"

        mock_load_models.return_value = MagicMock(
            classifier=MagicMock(), encoder=MagicMock(), embedder=mock_st
        )
        result = match_score(resume, jd)

        assert isinstance(result["matching_keywords"], list)
        assert isinstance(result["missing_keywords"], list)


class TestIntegration:
    """Integration tests requiring actual models (skipped if models not present)."""

    @pytest.mark.integration
    def test_predict_role_integration(self, sample_resume_text, models_dir):
        """Integration test for predict_role with real models."""
        from utils import screener

        result = screener.predict_role(sample_resume_text)
        assert "predicted_role" in result
        assert "confidence" in result
        assert isinstance(result["predicted_role"], str)

    @pytest.mark.integration
    def test_match_score_integration(
        self, sample_resume_text, sample_job_description, models_dir
    ):
        """Integration test for match_score with real models."""
        from utils import screener

        result = screener.match_score(sample_resume_text, sample_job_description)
        assert "score" in result
        assert "%" in result["score"]


# ─── Defense-in-Depth Validation Tests ────────────────────────────────────────


class TestDefenseInDepthLayer1:
    """
    Layer 1: Entry point validation in _load_models().

    Defense-in-depth: Validates classifier has required metadata at load time.
    See also: tests/test_integration.py::TestRegressionGuards for artifact tests.
    """

    def test_load_models_raises_when_classifier_missing_st_model_name(self, tmp_path):
        """_load_models should fail fast if classifier lacks st_model_name_ attribute."""
        from utils import screener

        with (
            patch.object(screener, "bundle_dir", return_value=tmp_path),
            patch.object(screener, "load_pair", return_value=(object(), MagicMock())),
            patch.object(screener, "_load_embedder") as embedder,
        ):
            with pytest.raises(RuntimeError, match="st_model_name_"):
                screener._load_models()
            embedder.assert_not_called()
            assert screener._runtime is None


class TestDefenseInDepthLayer2:
    """
    Layer 2: Business logic validation in predict_role().

    Defense-in-depth: Validates embedding dimensions match classifier expectations.
    """

    @patch("utils.screener._load_models")
    def test_predict_role_raises_on_feature_dimension_mismatch(
        self, mock_load_models, sample_resume_text
    ):
        """predict_role should fail with clear error if embedding dims don't match classifier."""
        from utils.screener import predict_role

        # Mock ST model returning 384-dim embeddings
        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])

        # Mock classifier expecting 768-dim features
        mock_clf = MagicMock()
        mock_clf.n_features_in_ = 768  # Expecting 768
        mock_clf.st_model_name_ = "all-mpnet-base-v2"

        mock_enc = MagicMock()

        mock_load_models.return_value = MagicMock(
            classifier=mock_clf, encoder=mock_enc, embedder=mock_st
        )
        with pytest.raises(ValueError, match="dimension mismatch"):
            predict_role(sample_resume_text)


# ═══════════════════════════════════════════════════════════════════════════════
# DEFENSE-IN-DEPTH TESTS - Layer 3: Environment Isolation
# ═══════════════════════════════════════════════════════════════════════════════


class TestDefenseInDepthLayer3:
    """
    Layer 3: Environment Guard - prevents module-level state leakage between tests.

    Background: The cached runtime can
    persist between tests, causing test pollution. This layer ensures clean state
    via reset_models() called by an autouse fixture.
    """

    def test_reset_models_clears_all_module_globals(self):
        """reset_models() should reset all module-level state to initial values."""
        from utils import screener
        from utils.screener import reset_models

        # Pollute module state
        screener._runtime = screener.Runtime(
            screener.bundle_dir(), MagicMock(), MagicMock(), MagicMock()
        )
        assert screener.models_loaded() is True

        # Reset
        reset_models()

        # Verify clean state
        assert screener.model_info() is None
        assert screener._runtime is None
        assert screener.models_loaded() is False
        assert screener._ST_MODEL_NAME == "all-mpnet-base-v2"
