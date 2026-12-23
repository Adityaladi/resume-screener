"""Tests for training script helper functions and import safety."""

import importlib

import numpy as np
import pandas as pd
import pytest

SMALL_ROWS = 2
SMALL_EMB_COLS = 3
SMALL_TFIDF_COLS = 2
SMALL_STRUCT_COLS = 1
FEATURE_COLS = SMALL_EMB_COLS + SMALL_TFIDF_COLS + SMALL_STRUCT_COLS
SPLIT_ROWS = 25
SPLIT_FEATURE_COLS = 4
SPLIT_CLASSES = 5
SPLIT_CLASS_REPEATS = 5
TRAIN_ROWS = 4
TRAIN_COLS = 1
TEST_ROWS = 2
EMPTY_ROWS = 0
EMPTY_COLS = 2
ROW_MISMATCH_DELTA = 1
MISMATCH_LABELS = np.array([0, 1])
SINGLE_MODEL_X_TRAIN = np.array([[0.0], [1.0], [0.0], [1.0]])
SINGLE_MODEL_Y_TRAIN = np.array([0, 1, 0, 1])
SINGLE_MODEL_X_TEST = np.array([[0.0], [1.0]])
SINGLE_MODEL_Y_TEST = np.array([0, 1])
SUMMARY_ACCURACY = 0.8
SUMMARY_F1 = 0.75


def _raise_on_call(name: str):
    def _raise(*_args, **_kwargs):
        raise AssertionError(f"{name} called on import")

    return _raise


def _guard_import_side_effects(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pd, "read_csv", _raise_on_call("pd.read_csv"))
    monkeypatch.setattr(np, "load", _raise_on_call("np.load"))


def test_optimized_train_import_does_not_execute(monkeypatch, tmp_path):
    """Importing optimized_train should not run training."""
    _guard_import_side_effects(monkeypatch, tmp_path)
    import scripts.optimized_train as optimized_train

    importlib.reload(optimized_train)
    assert not list(tmp_path.iterdir())


def test_simplified_train_import_does_not_execute(monkeypatch, tmp_path):
    """Importing simplified_train should not run training."""
    _guard_import_side_effects(monkeypatch, tmp_path)
    import scripts.simplified_train as simplified_train

    importlib.reload(simplified_train)
    assert not list(tmp_path.iterdir())


def test_optimized_load_paths_returns_repo_paths():
    """Helper should return repo-relative directories."""
    import scripts.optimized_train as optimized_train

    cache_dir, models_dir, reports_dir, data_path = optimized_train._load_paths()
    base_dir = optimized_train.Path(optimized_train.__file__).resolve().parent.parent

    assert cache_dir == base_dir / "models" / "cache"
    assert models_dir == base_dir / "models"
    assert reports_dir == base_dir / "reports"
    assert data_path == base_dir / "data" / "resumes_final.csv"


def test_build_feature_matrix_shapes():
    """Helper should return stacked feature matrix and scalers."""
    import scripts.optimized_train as optimized_train

    emb = np.zeros((SMALL_ROWS, SMALL_EMB_COLS))
    tfidf = np.ones((SMALL_ROWS, SMALL_TFIDF_COLS))
    struct = np.ones((SMALL_ROWS, SMALL_STRUCT_COLS))

    features, scaler_tfidf, scaler_struct = optimized_train._build_feature_matrix(
        emb,
        tfidf,
        struct,
    )

    assert features.shape == (SMALL_ROWS, FEATURE_COLS)
    assert hasattr(scaler_tfidf, "fit")
    assert hasattr(scaler_struct, "fit")


def test_optimized_split_data_shapes():
    """Split helper should preserve row counts."""
    import scripts.optimized_train as optimized_train

    features = np.zeros((SPLIT_ROWS, SPLIT_FEATURE_COLS))
    labels = np.repeat(np.arange(SPLIT_CLASSES), SPLIT_CLASS_REPEATS)
    labels = labels.astype(int)

    x_train, x_test, y_train, y_test = optimized_train._split_data(features, labels)
    x_train_two, x_test_two, y_train_two, y_test_two = optimized_train._split_data(
        features,
        labels,
    )

    assert x_train.shape[0] + x_test.shape[0] == SPLIT_ROWS
    assert y_train.shape[0] + y_test.shape[0] == SPLIT_ROWS
    assert np.unique(np.concatenate([y_train, y_test])).size == np.unique(labels).size
    assert np.array_equal(x_train, x_train_two)
    assert np.array_equal(x_test, x_test_two)
    assert np.array_equal(y_train, y_train_two)
    assert np.array_equal(y_test, y_test_two)


def test_simplified_load_paths_returns_repo_paths():
    """Helper should return repo-relative directories."""
    import scripts.simplified_train as simplified_train

    cache_dir, models_dir, reports_dir, data_path = simplified_train._load_paths()
    base_dir = simplified_train.Path(simplified_train.__file__).resolve().parent.parent

    assert cache_dir == base_dir / "models" / "cache"
    assert models_dir == base_dir / "models"
    assert reports_dir == base_dir / "reports"
    assert data_path == base_dir / "data" / "resumes_final.csv"


def test_simplified_build_feature_matrix_shapes():
    """Helper should return stacked feature matrix and scalers."""
    import scripts.simplified_train as simplified_train

    emb = np.zeros((SMALL_ROWS, SMALL_EMB_COLS))
    tfidf = np.ones((SMALL_ROWS, SMALL_TFIDF_COLS))
    struct = np.ones((SMALL_ROWS, SMALL_STRUCT_COLS))

    features, scaler_tfidf, scaler_struct = simplified_train._build_feature_matrix(
        emb,
        tfidf,
        struct,
    )

    assert features.shape == (SMALL_ROWS, FEATURE_COLS)
    assert hasattr(scaler_tfidf, "fit")
    assert hasattr(scaler_struct, "fit")


def test_simplified_build_feature_matrix_raises_on_mismatched_rows():
    """Helper should raise when row counts do not align."""
    import scripts.simplified_train as simplified_train

    emb = np.zeros((SMALL_ROWS, SMALL_EMB_COLS))
    tfidf = np.ones((SMALL_ROWS + 1, SMALL_TFIDF_COLS))
    struct = np.ones((SMALL_ROWS, SMALL_STRUCT_COLS))

    with pytest.raises(ValueError, match="row counts must match"):
        simplified_train._build_feature_matrix(emb, tfidf, struct)


def test_simplified_split_data_shapes():
    """Split helper should preserve row counts."""
    import scripts.simplified_train as simplified_train

    features = np.zeros((SPLIT_ROWS, SPLIT_FEATURE_COLS))
    labels = np.repeat(np.arange(SPLIT_CLASSES), SPLIT_CLASS_REPEATS)

    x_train, x_test, y_train, y_test = simplified_train._split_data(features, labels)
    x_train_two, x_test_two, y_train_two, y_test_two = simplified_train._split_data(
        features,
        labels,
    )

    assert x_train.shape[0] + x_test.shape[0] == SPLIT_ROWS
    assert y_train.shape[0] + y_test.shape[0] == SPLIT_ROWS
    assert np.unique(np.concatenate([y_train, y_test])).size == np.unique(labels).size
    assert np.array_equal(x_train, x_train_two)
    assert np.array_equal(x_test, x_test_two)
    assert np.array_equal(y_train, y_train_two)
    assert np.array_equal(y_test, y_test_two)


def test_simplified_split_data_raises_on_mismatched_lengths():
    """Split helper should raise when feature rows and labels differ."""
    import scripts.simplified_train as simplified_train

    features = np.zeros((SMALL_ROWS + ROW_MISMATCH_DELTA, SPLIT_FEATURE_COLS))
    labels = MISMATCH_LABELS

    with pytest.raises(ValueError, match="features rows must match labels length"):
        simplified_train._split_data(features, labels)


def test_simplified_load_training_data_returns_df_labels_encoder(monkeypatch):
    """Helper should return df, labels, and label encoder."""
    import scripts.simplified_train as simplified_train

    sample_df = pd.DataFrame({"category": ["Sales", "Business", "Engineering"]})
    monkeypatch.setattr(pd, "read_csv", lambda _path: sample_df)

    df, labels, label_encoder = simplified_train._load_training_data(
        simplified_train.Path("/tmp/sample.csv"),
    )

    assert df is sample_df
    assert labels.shape[0] == sample_df.shape[0]
    class_names_lower = [
        str(name).lower() for name in np.asarray(label_encoder.classes_)
    ]
    assert "business" in class_names_lower
    assert "sales" not in class_names_lower


def test_simplified_load_training_data_raises_on_empty_data(monkeypatch):
    """Helper should raise when training data is empty."""
    import scripts.simplified_train as simplified_train

    empty_df = pd.DataFrame({"category": []})
    monkeypatch.setattr(pd, "read_csv", lambda _path: empty_df)

    with pytest.raises(ValueError, match="training data is empty"):
        simplified_train._load_training_data(simplified_train.Path("/tmp/sample.csv"))


def test_simplified_load_training_data_raises_on_missing_category(monkeypatch):
    """Helper should raise when the category column is missing."""
    import scripts.simplified_train as simplified_train

    sample_df = pd.DataFrame({"role": ["Sales"]})
    monkeypatch.setattr(pd, "read_csv", lambda _path: sample_df)

    with pytest.raises(ValueError, match="missing required column: category"):
        simplified_train._load_training_data(simplified_train.Path("/tmp/sample.csv"))


def test_simplified_train_single_model_returns_metrics_and_predictions():
    """Helper should return accuracy, f1, and predictions in that order."""
    import scripts.simplified_train as simplified_train

    class RecordingEstimator:
        def fit(self, features, labels):
            self.inputs = features, labels

        def predict(self, features):
            assert features is SINGLE_MODEL_X_TEST
            return np.array([1, 1])

    model = RecordingEstimator()
    x_train = SINGLE_MODEL_X_TRAIN
    y_train = SINGLE_MODEL_Y_TRAIN
    x_test = SINGLE_MODEL_X_TEST
    y_test = SINGLE_MODEL_Y_TEST

    accuracy, f1, preds = simplified_train._train_single_model(
        model,
        x_train,
        y_train,
        x_test,
        y_test,
    )

    assert model.inputs[0] is x_train and model.inputs[1] is y_train
    assert accuracy == 0.5
    assert f1 == pytest.approx(1 / 3)
    assert isinstance(accuracy, float)
    assert isinstance(f1, float)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == y_test.shape


def test_simplified_load_cached_features_raises_on_missing_keys(monkeypatch):
    """Helper should raise when cached data is missing expected keys."""
    import scripts.simplified_train as simplified_train

    def _fake_load(_path):
        return {"wrong_key": np.zeros((SMALL_ROWS, SMALL_TFIDF_COLS))}

    monkeypatch.setattr(simplified_train.np, "load", _fake_load)

    with pytest.raises(ValueError, match="missing cached key: embeddings"):
        simplified_train._load_cached_features(simplified_train.Path("/tmp/cache"))


def test_simplified_load_cached_features_raises_on_empty_arrays(monkeypatch):
    """Helper should raise when cached arrays are empty."""
    import scripts.simplified_train as simplified_train

    def _fake_load(path):
        path_str = str(path)
        if "embeddings_mpnet" in path_str:
            return {"embeddings": np.zeros((EMPTY_ROWS, EMPTY_COLS))}
        if "tfidf_svd_features" in path_str:
            return {"tfidf_svd": np.zeros((SMALL_ROWS, SMALL_TFIDF_COLS))}
        if "structured_features" in path_str:
            return {"features": np.zeros((SMALL_ROWS, SMALL_STRUCT_COLS))}
        return {}

    monkeypatch.setattr(simplified_train.np, "load", _fake_load)

    with pytest.raises(ValueError, match="cached features are empty"):
        simplified_train._load_cached_features(simplified_train.Path("/tmp/cache"))


def test_simplified_summarize_results_returns_none(capsys):
    """Helper should not return a value."""
    import scripts.simplified_train as simplified_train

    result = simplified_train._summarize_results(
        SUMMARY_ACCURACY,
        SUMMARY_F1,
        False,
    )

    assert result is None


# ============================================================================
# Health-Fitness V3 Threshold Tuning Tests
# ============================================================================


def test_threshold_tuning_health_fitness_uses_local_band():
    """Targeted health-fitness threshold should use narrow local band search."""
    import scripts.optimized_train as optimized_train

    probabilities = np.array(
        [
            [0.2, 0.8],
            [0.7, 0.3],
            [0.9, 0.1],
            [0.85, 0.15],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.95, 0.05],
            [0.4, 0.6],
        ]
    )

    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 1])

    thresholds = optimized_train._tune_per_class_thresholds(
        probabilities,
        y_true,
        class_names=["business", "health-fitness"],
        targeted_class="health-fitness",
        target_local_band_half_width=0.02,
        target_local_band_step=0.01,
    )

    assert "local_band_used" in thresholds
    assert thresholds["local_band_used"] is True
    assert thresholds["health-fitness"] != 0.5


def test_calibration_beats_raw_selection_metadata():
    """Selection metadata should indicate when calibration beats raw scores."""
    import scripts.optimized_train as optimized_train

    probabilities_raw = np.array(
        [
            [0.1, 0.9],
            [0.2, 0.8],
            [0.15, 0.85],
            [0.05, 0.95],
            [0.9, 0.1],
            [0.85, 0.15],
            [0.95, 0.05],
            [0.8, 0.2],
            [0.3, 0.7],
            [0.4, 0.6],
            [0.35, 0.65],
            [0.25, 0.75],
        ]
    )

    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])

    probabilities_calibrated = probabilities_raw * 0.95 + 0.025

    selection = optimized_train._select_best_probability_source(
        probabilities_raw=probabilities_raw,
        probabilities_calibrated=probabilities_calibrated,
        y_true=y_true,
        class_names=["business", "health-fitness"],
    )

    assert "calibration_selected" in selection
    assert "raw_f1_macro" in selection
    assert "calibrated_f1_macro" in selection
    assert selection["calibration_selected"] in [True, False]


def test_selection_metadata_includes_gate_required_fields():
    """Selection metadata should include all fields required by v3 gate evaluator."""
    import scripts.optimized_train as optimized_train

    probabilities = np.array(
        [
            [0.2, 0.8],
            [0.7, 0.3],
            [0.9, 0.1],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.4, 0.6],
        ]
    )

    y_true = np.array([1, 0, 0, 1, 0, 1])

    metadata = optimized_train._build_selection_metadata(
        strategy="threshold_tuning_v3",
        calibration_method="sigmoid",
        probabilities=probabilities,
        y_true=y_true,
        class_names=["business", "health-fitness"],
        targeted_class="health-fitness",
    )

    required_fields = [
        "strategy",
        "calibration_method",
        "threshold_count",
        "weak_gate_passed",
        "weak_regressions",
        "targeted_class",
        "delta_weak_f1",
        "delta_macro_f1",
    ]

    for field in required_fields:
        assert field in metadata, f"Missing required gate field: {field}"

    assert isinstance(metadata["threshold_count"], int)
    assert isinstance(metadata["weak_gate_passed"], bool)
    assert isinstance(metadata["weak_regressions"], list)
    assert metadata["targeted_class"] == "health-fitness"
