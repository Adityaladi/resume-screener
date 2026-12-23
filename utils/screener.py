"""
utils/screener.py
-----------------
Core resume screening logic:
  - predict_role(): classifies a resume using sentence-transformer embeddings
  - match_score():  computes semantic similarity between resume and job description

Both operations retain a single verified snapshot for the entire request.
"""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from config.categories import VALID_CATEGORIES
from utils.keywords import keyword_gap
from utils.preprocessor import clean_text
from utils.runtime_assets import HELP, bundle_dir, load_pair, prepare_nlp

_ST_MODEL_NAME = "all-mpnet-base-v2"


@dataclass(frozen=True)
class Runtime:
    directory: Path
    classifier: SVC
    encoder: LabelEncoder
    embedder: SentenceTransformer


_runtime: Runtime | None = None
_lock = Lock()


def reset_models() -> None:
    global _runtime
    with _lock:
        _runtime = None


def _validate_pair(clf: SVC, encoder: LabelEncoder) -> None:
    if getattr(clf, "st_model_name_", None) != _ST_MODEL_NAME:
        raise RuntimeError(f"Wrong or missing st_model_name_. {HELP}")
    if (
        not isinstance(clf, SVC)
        or clf.kernel != "rbf"
        or not clf.probability
        or clf.C != 10
        or clf.class_weight != "balanced"
        or clf.n_features_in_ != 768
        or not isinstance(encoder, LabelEncoder)
        or len(encoder.classes_) != 15
        or len(set(encoder.classes_)) != 15
        or not np.array_equal(encoder.classes_, VALID_CATEGORIES)
        or not np.array_equal(np.sort(clf.classes_), np.arange(15))
    ):
        raise RuntimeError(f"Incompatible SVC or label mapping. {HELP}")


def _load_embedder(directory: Path) -> SentenceTransformer:
    return SentenceTransformer(
        str(directory / "mpnet"),
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )


def _build_runtime(directory: Path) -> Runtime:
    clf, encoder = load_pair(directory)
    _validate_pair(clf, encoder)
    prepare_nlp()
    embedder = _load_embedder(directory)
    probe = embedder.encode(
        [clean_text("Python SQL machine learning")],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if probe.shape != (1, 768) or not np.isfinite(probe).all():
        raise RuntimeError(f"Incompatible embedding. {HELP}")
    _prediction(clf, encoder, probe)
    return Runtime(directory, clf, encoder, embedder)


def _load_models() -> Runtime:
    global _runtime
    with _lock:
        directory = bundle_dir()
        if _runtime is None or _runtime.directory != directory:
            _runtime = None
            try:
                _runtime = _build_runtime(directory)
            except (ValueError, OSError) as exc:
                raise RuntimeError(f"Runtime initialization failed. {HELP}") from exc
        return _runtime


def _published_runtime() -> Runtime | None:
    """Snapshot the fully initialized object without waiting for a cold build."""
    runtime = _runtime
    try:
        if runtime is not None and runtime.directory == bundle_dir():
            return runtime
    except (OSError, RuntimeError):
        return None
    return None


def models_loaded() -> bool:
    return _published_runtime() is not None


def runtime_labels() -> list[str]:
    """Use the manifest only when there is no published encoder."""
    runtime = _published_runtime()
    return list(runtime.encoder.classes_) if runtime else VALID_CATEGORIES.copy()


def model_info() -> dict[str, str] | None:
    runtime = _published_runtime()
    if runtime is None:
        return None
    return {
        "embedding_model": _ST_MODEL_NAME,
        "classifier_type": type(runtime.classifier).__name__,
        "trained_with_embedding": runtime.classifier.st_model_name_,
    }


def ensure_ready() -> int:
    """Reuse the locked, prediction-tested runtime for this bundle revision."""
    return len(_load_models().encoder.classes_)


def _validated(text: str, field: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    cleaned = clean_text(text)
    if not cleaned.strip():
        raise ValueError(f"{field} must contain usable words.")
    return cleaned


def _prediction(classifier, encoder, embedding: np.ndarray) -> dict:
    if not hasattr(classifier, "predict_proba"):
        raise ValueError("Classifier must support probabilities.")
    classes = np.asarray(classifier.classes_)
    vote = np.asarray(classifier.predict(embedding))
    probabilities = np.asarray(classifier.predict_proba(embedding), dtype=float)
    if (
        classes.ndim != 1
        or not np.issubdtype(classes.dtype, np.integer)
        or not np.array_equal(np.sort(classes), np.arange(classes.size))
        or vote.shape != (1,)
        or vote[0] not in classes
        or probabilities.shape != (1, classes.size)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.isclose(probabilities.sum(), 1)
    ):
        raise ValueError("Invalid classifier classes, vote or probabilities.")
    row = probabilities[0]
    # SVC votes and the calibrated probability winner can differ.
    confidence = float(row[np.flatnonzero(classes == vote[0])[0]]) * 100
    result = {
        "predicted_role": encoder.inverse_transform(vote)[0],
        "confidence": f"{confidence:.1f}%",
        "top_3": [
            {
                "role": encoder.inverse_transform([classes[i]])[0],
                "confidence": f"{float(row[i]) * 100:.1f}%",
            }
            for i in np.argsort(-row, kind="stable")[:3]
        ],
    }
    if confidence < 60:
        result["warning"] = (
            "Low confidence — resume may be too general or cross-functional."
        )
    return result


def predict_role(resume_text: str) -> dict:
    """
    Predict the most likely job category for a given resume.

    Pipeline:
      raw text → clean → ST embedding → classifier → category label

    Args:
        resume_text: Raw (uncleaned) resume text.

    Returns:
        dict:
            - predicted_role (str)
            - confidence (str)
            - top_3 (list of {role, confidence})
            - warning (str | None) if confidence < 60%
    """
    cleaned = _validated(resume_text, "resume_text")
    runtime = _load_models()

    # Preserve the normalized training representation.
    embedding = runtime.embedder.encode(
        [cleaned],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Layer 2: Validate feature dimension matches classifier expectation
    expected_features = runtime.classifier.n_features_in_
    if embedding.shape != (1, expected_features):
        raise ValueError(
            f"Feature dimension mismatch: embedding shape {embedding.shape}, "
            f"but classifier expects {expected_features} features. "
            f"Verify classifier was trained with embedding model '{_ST_MODEL_NAME}'."
        )

    return _prediction(runtime.classifier, runtime.encoder, embedding)


# ─── match_score ──────────────────────────────────────────────────────────────
def match_score(resume_text: str, job_description: str) -> dict:
    """
    Compute how well a resume matches a job description.

    Uses ST semantic similarity and independently compares job wording.

    Args:
        resume_text:     Raw resume text.
        job_description: Raw job description text.

    Returns:
        dict:
            - score (str)
            - matching_keywords (list)
            - missing_keywords (list)
            - recommendation (str)
    """
    cleaned_resume = _validated(resume_text, "resume_text")
    cleaned_jd = _validated(job_description, "job_description")
    return _compare(
        _load_models().embedder,
        resume_text,
        job_description,
        cleaned_resume,
        cleaned_jd,
    )


def matching_only():
    """Return a scorer with no dependency on serialized classification artifacts."""
    from utils.runtime_assets import matching_dir, verify_mpnet

    directory = matching_dir()
    verify_mpnet(directory)
    prepare_nlp()
    embedder = _load_embedder(directory)

    def score(resume: str, job: str) -> dict:
        return _compare(
            embedder,
            resume,
            job,
            _validated(resume, "resume_text"),
            _validated(job, "job_description"),
        )

    return score


def _compare(
    embedder, resume_text, job_description, cleaned_resume, cleaned_jd
) -> dict:

    # ── Semantic similarity ───────────────────────────────────────────────────
    embeddings = embedder.encode(
        [cleaned_resume, cleaned_jd],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    if not np.isfinite(similarity):
        raise ValueError("Nonfinite similarity.")
    score = round(float(np.clip(similarity, 0, 1)) * 100, 1)
    matching_keywords, missing_keywords = keyword_gap(resume_text, job_description)

    # ── Recommendation ────────────────────────────────────────────────────────
    level = "Strong" if score >= 80 else "Moderate" if score >= 60 else "Weak"
    recommendation = (
        f"{level} match in wording. Check whether any unmentioned terms "
        "accurately describe your experience before adding them."
    )

    return {
        "score": f"{score}%",
        "matching_keywords": matching_keywords,
        "missing_keywords": missing_keywords,
        "recommendation": recommendation,
    }
