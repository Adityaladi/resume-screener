"""
Simplified Training Script - 200 iterations, single strategy
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

HIST_MAX_ITER = 200
HIST_LEARNING_RATE = 0.08
HIST_MIN_SAMPLES_LEAF = 20
HIST_L2_REGULARIZATION = 0.1
MODEL_RANDOM_STATE = 42
CLASS_WEIGHT_STRATEGY = "balanced"
TEST_SIZE = 0.2
TARGET_ACCURACY = 0.85
PERCENT_MULTIPLIER = 100.0
HEADER_WIDTH = 60
CLASS_F1_THRESHOLD = 0.80
CLASS_LABEL_WIDTH = 20
TARGET_DISPLAY = "85.00%"
TARGET_DISPLAY_SHORT = "85%"
MODEL_NAME = "HGB_200iter_ClassWeight"
CLASS_MERGE_LABEL = "SALES -> BUSINESS"
EMBEDDINGS_FILENAME = "embeddings_mpnet.npz"
TFIDF_FILENAME = "tfidf_svd_features.npz"
STRUCTURED_FILENAME = "structured_features.npz"
MODEL_FILENAME = "classifier_final_hgb_200iter.pkl"
TFIDF_SCALER_FILENAME = "scaler_tfidf_final.pkl"
STRUCT_SCALER_FILENAME = "scaler_struct_final.pkl"
LABEL_ENCODER_FILENAME = "label_encoder_final.pkl"
REPORT_FILENAME_TEMPLATE = "classification_report_simplified_{timestamp}.json"


def _print_header() -> None:
    print("=" * HEADER_WIDTH)
    print("SIMPLIFIED TRAINING - 200 iterations, single strategy")
    print("=" * HEADER_WIDTH)


def _load_paths() -> tuple[Path, Path, Path, Path]:
    base_dir = Path(__file__).resolve().parent.parent
    cache_dir = base_dir / "models" / "cache"
    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"
    data_path = base_dir / "data" / "resumes_final.csv"
    return cache_dir, models_dir, reports_dir, data_path


def _load_training_data(
    data_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    print("\n[1] Loading data with SALES -> BUSINESS merge...")
    df = pd.read_csv(data_path)
    if "category" not in df.columns:
        raise ValueError("missing required column: category")
    if df.empty:
        raise ValueError("training data is empty")
    categories = df["category"].str.lower()
    categories = categories.replace("sales", "business")
    print(f"    Classes after merge: {categories.nunique()}")

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(categories)
    return df, labels, label_encoder


def _load_cached_features(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    print("\n[2] Loading cached features...")
    embeddings_file = np.load(cache_dir / EMBEDDINGS_FILENAME)
    if "embeddings" not in embeddings_file:
        raise ValueError("missing cached key: embeddings")
    embeddings = embeddings_file["embeddings"]
    tfidf_file = np.load(cache_dir / TFIDF_FILENAME)
    if "tfidf_svd" not in tfidf_file:
        raise ValueError("missing cached key: tfidf_svd")
    tfidf = tfidf_file["tfidf_svd"]
    structured_file = np.load(cache_dir / STRUCTURED_FILENAME)
    if "features" not in structured_file:
        raise ValueError("missing cached key: features")
    structured = structured_file["features"]
    if embeddings.shape[0] == 0 or tfidf.shape[0] == 0 or structured.shape[0] == 0:
        raise ValueError("cached features are empty")
    return embeddings, tfidf, structured


def _build_feature_matrix(
    embeddings: np.ndarray,
    tfidf: np.ndarray,
    structured: np.ndarray,
) -> tuple[np.ndarray, StandardScaler, StandardScaler]:
    if (
        embeddings.shape[0] != tfidf.shape[0]
        or embeddings.shape[0] != structured.shape[0]
    ):
        raise ValueError("row counts must match")
    scaler_tfidf = StandardScaler()
    scaler_struct = StandardScaler()
    tfidf_scaled = scaler_tfidf.fit_transform(tfidf)
    struct_scaled = scaler_struct.fit_transform(structured)
    features = np.hstack([embeddings, tfidf_scaled, struct_scaled])
    print(f"    Combined features: {features.shape}")
    return features, scaler_tfidf, scaler_struct


def _split_data(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    print("\n[3] Creating train/test split...")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features rows must match labels length")
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=MODEL_RANDOM_STATE,
        stratify=labels,
    )
    print(f"    Train: {x_train.shape[0]}, Test: {x_test.shape[0]}")
    return x_train, x_test, y_train, y_test


def _build_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=HIST_MAX_ITER,
        learning_rate=HIST_LEARNING_RATE,
        max_depth=None,
        min_samples_leaf=HIST_MIN_SAMPLES_LEAF,
        l2_regularization=HIST_L2_REGULARIZATION,
        random_state=MODEL_RANDOM_STATE,
        class_weight=CLASS_WEIGHT_STRATEGY,
    )


def _train_single_model(
    model: HistGradientBoostingClassifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    print(f"\n    Accuracy: {accuracy * PERCENT_MULTIPLIER:.2f}%")
    print(f"    F1 Score: {f1 * PERCENT_MULTIPLIER:.2f}%")
    return accuracy, f1, predictions


def _summarize_results(accuracy: float, f1: float, target_achieved: bool) -> None:
    print("\n" + "=" * HEADER_WIDTH)
    print("RESULTS")
    print("=" * HEADER_WIDTH)
    print(f"Model: {MODEL_NAME}")
    print(f"Accuracy: {accuracy * PERCENT_MULTIPLIER:.2f}%")
    print(f"F1 Score: {f1 * PERCENT_MULTIPLIER:.2f}%")
    print(f"Target: {TARGET_DISPLAY}")
    print(f"Gap: {(TARGET_ACCURACY - accuracy) * PERCENT_MULTIPLIER:.2f}%")
    if target_achieved:
        print("Status: TARGET ACHIEVED")
    else:
        print("Status: TARGET NOT MET")


def _print_class_report(
    label_encoder: LabelEncoder,
    y_test: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    print("\nPer-class F1 scores:")
    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
    )
    for cls in sorted(label_encoder.classes_):
        f1_cls = report[cls]["f1-score"]
        status = "OK" if f1_cls >= CLASS_F1_THRESHOLD else "WEAK"
        print(
            f"  {cls:{CLASS_LABEL_WIDTH}s}: {f1_cls * PERCENT_MULTIPLIER:.1f}%"
            f" [{status}]"
        )
    return report


def _save_report(
    reports_dir: Path,
    report: dict,
    accuracy: float,
    target_achieved: bool,
) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report["model_name"] = MODEL_NAME
    report["class_merge"] = CLASS_MERGE_LABEL
    report["accuracy"] = accuracy
    report["target_achieved"] = target_achieved
    with open(
        reports_dir / REPORT_FILENAME_TEMPLATE.format(timestamp=timestamp),
        "w",
    ) as file_handle:
        json.dump(report, file_handle, indent=2)
    print("\nReport saved to reports/")


def _save_artifacts_if_target(
    models_dir: Path,
    model: HistGradientBoostingClassifier,
    scalers: tuple[StandardScaler, StandardScaler],
    label_encoder: LabelEncoder,
    target_achieved: bool,
) -> None:
    if target_achieved:
        print("\n[SUCCESS] TARGET ACHIEVED!")
        scaler_tfidf, scaler_struct = scalers
        joblib.dump(model, models_dir / MODEL_FILENAME)
        joblib.dump(scaler_tfidf, models_dir / TFIDF_SCALER_FILENAME)
        joblib.dump(scaler_struct, models_dir / STRUCT_SCALER_FILENAME)
        joblib.dump(label_encoder, models_dir / LABEL_ENCODER_FILENAME)
        print("Model and artifacts saved!")


def main() -> None:
    _print_header()
    cache_dir, models_dir, reports_dir, data_path = _load_paths()
    _, labels, label_encoder = _load_training_data(data_path)
    embeddings, tfidf, structured = _load_cached_features(cache_dir)
    features, scaler_tfidf, scaler_struct = _build_feature_matrix(
        embeddings,
        tfidf,
        structured,
    )
    x_train, x_test, y_train, y_test = _split_data(features, labels)

    print("\n[4] Training HGB (200 iter) with balanced class weights...")
    model = _build_model()
    accuracy, f1, predictions = _train_single_model(
        model,
        x_train,
        y_train,
        x_test,
        y_test,
    )
    target_achieved = accuracy >= TARGET_ACCURACY
    _summarize_results(accuracy, f1, target_achieved)
    _save_artifacts_if_target(
        models_dir,
        model,
        (scaler_tfidf, scaler_struct),
        label_encoder,
        target_achieved,
    )
    report = _print_class_report(label_encoder, y_test, predictions)
    _save_report(reports_dir, report, accuracy, target_achieved)

    print("\n" + "=" * HEADER_WIDTH)
    print("SUMMARY")
    print("=" * HEADER_WIDTH)
    print("Strategy: HGB with 200 iterations + balanced class weights")
    print(f"Best Model: {MODEL_NAME}")
    print(f"Accuracy: {accuracy * PERCENT_MULTIPLIER:.2f}%")
    print(
        f"{TARGET_DISPLAY_SHORT} Target: {'ACHIEVED' if target_achieved else 'NOT MET'}"
    )
    print("Errors: None")


if __name__ == "__main__":
    raise SystemExit("Retired research CLI: see reports/R3_ENTRYPOINTS.md")
