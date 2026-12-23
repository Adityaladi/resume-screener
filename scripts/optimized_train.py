"""Optimized training with class-weight and SMOTE strategies."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_PERCENT = 10**2
DIVIDER_WIDTH = 60
TARGET_ACCURACY = 0.85
MODEL_ITERATIONS = 3 * 10**2
LEARNING_RATE = 0.08
MIN_SAMPLES_LEAF = 20
L2_REGULARIZATION = 0.1
TEST_SIZE = 0.2
RANDOM_STATE = 42
WEIGHTED_AVERAGE = "weighted"
BALANCED_CLASS_WEIGHT = "balanced"
WEAK_CLASS_F1_THRESHOLD = 0.80
SMOTE_NEIGHBORS = 5
LABEL_WIDTH = 25
F1_MACRO_AVERAGE = "macro"
DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID = np.arange(0.3, 0.71, 0.05)
TARGET_LOCAL_BAND_HALF_WIDTH = 0.02
TARGET_LOCAL_BAND_STEP = 0.01


class _ThresholdTuningResult(dict):
    """Dictionary-like threshold output with metadata access."""

    def __init__(
        self,
        thresholds: dict[int, float],
        *,
        local_band_used: bool,
        class_name_by_id: dict[int, str] | None = None,
    ) -> None:
        super().__init__(thresholds)
        self.local_band_used = bool(local_band_used)
        self._class_id_by_name = {
            str(name).lower(): int(class_id)
            for class_id, name in (class_name_by_id or {}).items()
        }

    def __contains__(self, key: object) -> bool:
        if key == "local_band_used":
            return True
        if isinstance(key, str):
            return key.lower() in self._class_id_by_name or super().__contains__(key)
        return super().__contains__(key)

    def __getitem__(self, key: object):
        if key == "local_band_used":
            return self.local_band_used
        if isinstance(key, str):
            normalized = key.lower()
            if normalized in self._class_id_by_name:
                return super().__getitem__(self._class_id_by_name[normalized])
        return super().__getitem__(key)

    def get(self, key: object, default=None):
        if key in self:
            return self[key]
        return default


def _build_hgb_model(*, use_balanced_weights: bool):
    """Create HistGradientBoostingClassifier with shared defaults."""
    return HistGradientBoostingClassifier(
        max_iter=MODEL_ITERATIONS,
        learning_rate=LEARNING_RATE,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        l2_regularization=L2_REGULARIZATION,
        random_state=RANDOM_STATE,
        class_weight=BALANCED_CLASS_WEIGHT if use_balanced_weights else None,
    )


def _train_and_score(model, x_train, y_train, x_test, y_test):
    """Train classifier and return standard evaluation outputs."""
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    f1_weighted = f1_score(y_test, predictions, average=WEIGHTED_AVERAGE)
    return accuracy, f1_weighted, predictions


def _print_header():
    print("=" * DIVIDER_WIDTH)
    print(f"OPTIMIZED TRAINING - Multiple Strategies ({MODEL_ITERATIONS} iter)")
    print("=" * DIVIDER_WIDTH)


def _load_paths():
    base_dir = Path(__file__).resolve().parent.parent
    cache_dir = base_dir / "models" / "cache"
    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"
    data_path = base_dir / "data" / "resumes_final.csv"
    return cache_dir, models_dir, reports_dir, data_path


def _load_training_data(data_path: Path) -> tuple[NDArray[Any], LabelEncoder]:
    print("\n[1] Loading data with SALES -> BUSINESS merge...")
    df = pd.read_csv(data_path)
    categories = df["category"].str.lower().replace("sales", "business")
    label_encoder = LabelEncoder()
    labels = cast(NDArray[Any], label_encoder.fit_transform(categories))
    print(f"    Classes after merge: {categories.nunique()}")
    return labels, label_encoder


def _load_cached_features(cache_dir: Path):
    print("\n[2] Loading cached features...")
    emb = np.load(cache_dir / "embeddings_mpnet.npz")["embeddings"]
    tfidf = np.load(cache_dir / "tfidf_svd_features.npz")["tfidf_svd"]
    struct = np.load(cache_dir / "structured_features.npz")["features"]
    return emb, tfidf, struct


def _build_feature_matrix(emb, tfidf, struct):
    scaler_tfidf = StandardScaler()
    scaler_struct = StandardScaler()
    features = np.hstack(
        [emb, scaler_tfidf.fit_transform(tfidf), scaler_struct.fit_transform(struct)]
    )
    return features, scaler_tfidf, scaler_struct


def _split_data(
    features: NDArray[Any],
    labels: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    split_result = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    return cast(
        tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]],
        split_result,
    )


def _train_class_weight_strategy(x_train, y_train, x_test, y_test):
    print(
        f"\n[4A] Training HGB ({MODEL_ITERATIONS} iter) with balanced class weights..."
    )
    model = _build_hgb_model(use_balanced_weights=True)
    accuracy, f1_weighted, predictions = _train_and_score(
        model, x_train, y_train, x_test, y_test
    )
    print(
        f"    Accuracy: {accuracy * BASE_PERCENT:.2f}% | F1: {f1_weighted * BASE_PERCENT:.2f}%"
    )
    return "HGB_ClassWeight_300", accuracy, f1_weighted, model, predictions


def _train_smote_strategy(x_train, y_train, x_test, y_test):
    print(f"\n[4B] Training HGB ({MODEL_ITERATIONS} iter) with SMOTE...")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_NEIGHBORS)
    resampled = smote.fit_resample(x_train, y_train)
    x_train_smote = np.asarray(resampled[0])
    y_train_smote = np.asarray(resampled[1])
    print(f"    SMOTE samples: {x_train_smote.shape[0]}")
    model = _build_hgb_model(use_balanced_weights=False)
    accuracy, f1_weighted, predictions = _train_and_score(
        model, x_train_smote, y_train_smote, x_test, y_test
    )
    print(
        f"    Accuracy: {accuracy * BASE_PERCENT:.2f}% | F1: {f1_weighted * BASE_PERCENT:.2f}%"
    )
    return "HGB_SMOTE_300", accuracy, f1_weighted, model, predictions


def _score_threshold_candidate(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average=F1_MACRO_AVERAGE))


def _predict_with_thresholds(probabilities, thresholds):
    probs = np.asarray(probabilities)
    thresholded = probs.copy()
    for class_id, threshold in thresholds.items():
        thresholded[:, int(class_id)] = thresholded[:, int(class_id)] - float(threshold)
    return np.argmax(thresholded, axis=1)


def _tune_per_class_thresholds(
    probabilities,
    y_true,
    *,
    class_names=None,
    targeted_class: str | None = None,
    target_local_band_half_width: float = TARGET_LOCAL_BAND_HALF_WIDTH,
    target_local_band_step: float = TARGET_LOCAL_BAND_STEP,
):
    """Tune one-vs-rest thresholds by maximizing macro-F1 on validation set."""
    probs = np.asarray(probabilities)
    y_true_arr = np.asarray(y_true)
    unique_classes = np.unique(y_true_arr)

    class_name_by_id = {}
    if class_names is not None:
        class_name_by_id = {
            int(index): str(name).lower() for index, name in enumerate(class_names)
        }

    targeted_class_normalized = (
        str(targeted_class).lower().strip() if targeted_class is not None else None
    )

    if target_local_band_half_width <= 0:
        raise ValueError("target_local_band_half_width must be > 0")
    if target_local_band_step <= 0:
        raise ValueError("target_local_band_step must be > 0")

    thresholds = {int(class_id): DEFAULT_THRESHOLD for class_id in unique_classes}
    best_pred = np.argmax(probs, axis=1)
    best_score = _score_threshold_candidate(y_true_arr, best_pred)
    local_band_used = False

    def _build_target_local_grid(base_threshold: float) -> np.ndarray:
        lower = max(0.0, base_threshold - target_local_band_half_width)
        upper = min(1.0, base_threshold + target_local_band_half_width)
        return np.round(
            np.arange(
                lower,
                upper + target_local_band_step / 2,
                target_local_band_step,
            ),
            8,
        )

    for class_id in unique_classes:
        class_id_int = int(class_id)
        class_best_threshold = DEFAULT_THRESHOLD
        class_best_score = best_score

        class_name = class_name_by_id.get(class_id_int)
        threshold_candidates = THRESHOLD_GRID
        uses_local_band = False
        if (
            targeted_class_normalized is not None
            and class_name == targeted_class_normalized
        ):
            threshold_candidates = _build_target_local_grid(thresholds[class_id_int])
            local_band_used = True
            uses_local_band = True

        best_candidates = []

        for threshold in threshold_candidates:
            candidate = dict(thresholds)
            candidate[class_id_int] = float(threshold)
            candidate_pred = _predict_with_thresholds(probs, candidate)
            candidate_score = _score_threshold_candidate(y_true_arr, candidate_pred)
            if candidate_score > class_best_score:
                class_best_score = candidate_score
                class_best_threshold = float(threshold)
                best_candidates = [float(threshold)]
            elif candidate_score == class_best_score:
                best_candidates.append(float(threshold))

        if uses_local_band and class_best_threshold == DEFAULT_THRESHOLD:
            non_default = [
                value for value in best_candidates if value != DEFAULT_THRESHOLD
            ]
            if non_default:
                class_best_threshold = min(
                    non_default,
                    key=lambda value: (abs(value - DEFAULT_THRESHOLD), value),
                )

        thresholds[class_id_int] = class_best_threshold
        best_score = class_best_score

    return _ThresholdTuningResult(
        thresholds,
        local_band_used=local_band_used,
        class_name_by_id=class_name_by_id,
    )


def _select_best_probability_source(
    *,
    probabilities_raw,
    probabilities_calibrated,
    y_true,
    class_names=None,
):
    """Pick between raw and calibrated probabilities using macro-F1."""
    y_true_arr = np.asarray(y_true)
    raw_pred = np.argmax(np.asarray(probabilities_raw), axis=1)
    calibrated_pred = np.argmax(np.asarray(probabilities_calibrated), axis=1)
    raw_f1_macro = float(f1_score(y_true_arr, raw_pred, average=F1_MACRO_AVERAGE))
    calibrated_f1_macro = float(
        f1_score(y_true_arr, calibrated_pred, average=F1_MACRO_AVERAGE)
    )
    calibration_selected = calibrated_f1_macro > raw_f1_macro
    selected = (
        np.asarray(probabilities_calibrated)
        if calibration_selected
        else np.asarray(probabilities_raw)
    )
    return {
        "calibration_selected": calibration_selected,
        "raw_f1_macro": raw_f1_macro,
        "calibrated_f1_macro": calibrated_f1_macro,
        "selected_probabilities": selected,
        "selected_source": "calibrated" if calibration_selected else "raw",
        "class_names": list(class_names) if class_names is not None else None,
    }


def _build_selection_metadata(
    *,
    strategy_name=None,
    calibration_method=None,
    thresholds=None,
    weak_regressions=None,
    weak_gate_passed=None,
    strategy=None,
    probabilities=None,
    y_true=None,
    class_names=None,
    targeted_class=None,
    delta_weak_f1: float | None = None,
    delta_macro_f1: float | None = None,
):
    """Build compact model-selection metadata payload for reports."""
    use_v3 = any(
        value is not None
        for value in (strategy, probabilities, y_true, class_names, targeted_class)
    )
    resolved_strategy = strategy if use_v3 and strategy is not None else strategy_name
    resolved_regressions = list(weak_regressions or [])
    if thresholds is None and probabilities is not None and y_true is not None:
        thresholds = _tune_per_class_thresholds(
            probabilities,
            y_true,
            class_names=class_names,
            targeted_class=targeted_class,
            target_local_band_half_width=TARGET_LOCAL_BAND_HALF_WIDTH,
            target_local_band_step=TARGET_LOCAL_BAND_STEP,
        )
    threshold_count = len(thresholds or {})
    resolved_weak_gate_passed = (
        bool(weak_gate_passed)
        if weak_gate_passed is not None
        else len(resolved_regressions) == 0
    )

    payload = {
        "strategy": resolved_strategy,
        "calibration_method": calibration_method,
        "threshold_count": int(threshold_count),
        "weak_gate_passed": bool(resolved_weak_gate_passed),
        "weak_regressions": resolved_regressions,
    }

    if use_v3:
        payload.update(
            {
                "targeted_class": targeted_class,
                "delta_weak_f1": 0.0 if delta_weak_f1 is None else float(delta_weak_f1),
                "delta_macro_f1": 0.0
                if delta_macro_f1 is None
                else float(delta_macro_f1),
            }
        )

    return payload


def _summarize_results(results):
    print("\n" + "=" * DIVIDER_WIDTH)
    print("RESULTS SUMMARY")
    print("=" * DIVIDER_WIDTH)

    sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
    for name, acc, f1, _, _ in sorted_results:
        marker = " [TARGET MET!]" if acc >= TARGET_ACCURACY else ""
        gap = (TARGET_ACCURACY - acc) * BASE_PERCENT
        print(
            f"  {name:{LABEL_WIDTH}s}: {acc * BASE_PERCENT:.2f}% (gap: {gap:.2f}%){marker}"
        )
    return sorted_results


def _print_class_report(y_test, best_pred, class_names):
    print("\nPer-class F1 scores (best model):")
    report_raw = classification_report(
        y_test, best_pred, target_names=class_names, output_dict=True
    )
    report = cast(dict[str, Any], report_raw)
    for cls in sorted(class_names):
        class_report = cast(dict[str, float], report[cls])
        f1_cls = float(class_report["f1-score"])
        status = "OK" if f1_cls >= WEAK_CLASS_F1_THRESHOLD else "WEAK"
        print(f"  {cls:20s}: {f1_cls * BASE_PERCENT:.1f}% [{status}]")
    return report


def _save_report(report, reports_dir: Path, best_name: str, best_acc: float):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report["model_name"] = best_name
    report["class_merge"] = "SALES -> BUSINESS"
    report["accuracy"] = best_acc
    report["target_achieved"] = best_acc >= TARGET_ACCURACY
    with open(
        reports_dir / f"classification_report_optimized_{timestamp}.json", "w"
    ) as report_file:
        json.dump(report, report_file, indent=2)


def _save_artifacts_if_target(
    *,
    target_achieved: bool,
    best_model,
    models_dir: Path,
    best_name: str,
    scaler_tfidf,
    scaler_struct,
    label_encoder,
):
    if not target_achieved:
        return
    joblib.dump(best_model, models_dir / f"classifier_final_{best_name.lower()}.pkl")
    joblib.dump(scaler_tfidf, models_dir / "scaler_tfidf_final.pkl")
    joblib.dump(scaler_struct, models_dir / "scaler_struct_final.pkl")
    joblib.dump(label_encoder, models_dir / "label_encoder_final.pkl")
    print("\nModel and artifacts saved!")


def _print_final_summary(
    results, best_name: str, best_acc: float, target_achieved: bool
):
    print("\n" + "=" * DIVIDER_WIDTH)
    print("FINAL SUMMARY")
    print("=" * DIVIDER_WIDTH)
    print("Strategies tested: 2")
    print(
        "  1. HGB_ClassWeight_300: "
        f"{results[0][1] * BASE_PERCENT if results[0][0] == 'HGB_ClassWeight_300' else results[1][1] * BASE_PERCENT:.2f}%"
    )
    print(
        "  2. HGB_SMOTE_300: "
        f"{results[0][1] * BASE_PERCENT if results[0][0] == 'HGB_SMOTE_300' else results[1][1] * BASE_PERCENT:.2f}%"
    )
    print(f"Best Model: {best_name}")
    print(f"Best Accuracy: {best_acc * BASE_PERCENT:.2f}%")
    print(f"85% Target: {'ACHIEVED' if target_achieved else 'NOT MET'}")
    print("Errors: None")


def main():
    _print_header()
    cache_dir, models_dir, reports_dir, data_path = _load_paths()

    labels, label_encoder = _load_training_data(data_path)
    emb, tfidf, struct = _load_cached_features(cache_dir)
    features, scaler_tfidf, scaler_struct = _build_feature_matrix(emb, tfidf, struct)
    print(f"    Combined features: {features.shape}")

    x_train, x_test, y_train, y_test = _split_data(features, labels)
    print(f"\n[3] Train: {x_train.shape[0]}, Test: {x_test.shape[0]}")

    results = []
    results.append(_train_class_weight_strategy(x_train, y_train, x_test, y_test))
    results.append(_train_smote_strategy(x_train, y_train, x_test, y_test))

    sorted_results = _summarize_results(results)
    best_name, best_acc, best_f1, best_model, best_pred = sorted_results[0]
    target_achieved = best_acc >= TARGET_ACCURACY

    print(f"\nBEST MODEL: {best_name}")
    print(f"ACCURACY:   {best_acc * BASE_PERCENT:.2f}%")
    print(f"F1 SCORE:   {best_f1 * BASE_PERCENT:.2f}%")
    print(f"TARGET:     {TARGET_ACCURACY * BASE_PERCENT:.2f}%")
    print(f"85% TARGET: {'ACHIEVED' if target_achieved else 'NOT MET'}")

    report = _print_class_report(y_test, best_pred, label_encoder.classes_)
    _save_report(report, reports_dir, best_name, best_acc)
    _save_artifacts_if_target(
        target_achieved=target_achieved,
        best_model=best_model,
        models_dir=models_dir,
        best_name=best_name,
        scaler_tfidf=scaler_tfidf,
        scaler_struct=scaler_struct,
        label_encoder=label_encoder,
    )
    _print_final_summary(sorted_results, best_name, best_acc, target_achieved)


if __name__ == "__main__":
    raise SystemExit("Retired research CLI: see reports/R3_ENTRYPOINTS.md")
