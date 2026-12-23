"""Public scorer regressions; embeddings and SVC are deterministic doubles."""

from unittest.mock import Mock

import numpy as np
import pytest

from utils import screener


@pytest.fixture
def models(monkeypatch):
    clf, encoder, embedder = Mock(), Mock(), Mock()
    clf.classes_ = np.array([5, 0, 4, 2, 1, 3])
    clf.n_features_in_ = 768
    clf.predict.return_value = np.array([0])
    clf.predict_proba.return_value = np.array([[0.328, 0.283, 0.117, 0.1, 0.09, 0.082]])
    encoder.classes_ = np.array(
        ["DATA-SCIENCE", "SALES", "CHEF", "FINANCE", "BUSINESS", "TECHNOLOGY"]
    )
    encoder.inverse_transform.side_effect = lambda ids: encoder.classes_[ids]
    embedder.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 768))
    runtime = Mock(classifier=clf, encoder=encoder, embedder=embedder)
    monkeypatch.setattr(screener, "_load_models", Mock(return_value=runtime))
    return clf, embedder


def test_vote_disagrees_with_probability_winner(models):
    result = screener.predict_role("Python SQL machine learning")
    assert result["predicted_role"] == "DATA-SCIENCE"
    assert result["confidence"] == "28.3%"
    assert "Low confidence" in result["warning"]
    assert result["top_3"] == [
        {"role": "TECHNOLOGY", "confidence": "32.8%"},
        {"role": "DATA-SCIENCE", "confidence": "28.3%"},
        {"role": "BUSINESS", "confidence": "11.7%"},
    ]


def test_agreement_threshold_and_stable_ties(models):
    clf, _ = models
    clf.predict_proba.return_value = np.array([[0.2, 0.6, 0.2, 0, 0, 0]])
    result = screener.predict_role("Python SQL")
    assert result["confidence"] == "60.0%" and "warning" not in result
    assert [r["role"] for r in result["top_3"]] == [
        "DATA-SCIENCE",
        "TECHNOLOGY",
        "BUSINESS",
    ]


@pytest.mark.parametrize("bad", ["unknown", "duplicate", "width", "nan", "margin"])
def test_reject_inconsistent_classifier(models, bad):
    clf, _ = models
    if bad == "unknown":
        clf.predict.return_value = [9]
    elif bad == "duplicate":
        clf.classes_[2] = 0
    elif bad == "width":
        clf.predict_proba.return_value = np.array([[1.0]])
    elif bad == "nan":
        clf.predict_proba.return_value[0, 0] = np.nan
    else:
        del clf.predict_proba
        clf.decision_function.return_value = np.ones((1, 6))
    with pytest.raises(ValueError):
        screener.predict_role("Python SQL")


@pytest.mark.parametrize(
    "resume,job,common,missing",
    [
        (
            "Python SQL machine learning",
            "Python SQL machine learning",
            {"python", "sql", "machine learning"},
            set(),
        ),
        ("Python SQL pottery", "python SQL Docker SQL", {"python", "sql"}, {"docker"}),
        (
            "C++ C# .NET Power BI scikit-learn SQL",
            "cplusplus csharp dotnet powerbi sklearn sql",
            {"c++", "c#", ".net", "power bi", "scikit-learn", "sql"},
            set(),
        ),
        (
            "Machine vision and learning",
            "machine learning",
            set(),
            {"machine learning"},
        ),
    ],
)
def test_partition_job_terms(models, resume, job, common, missing):
    result = screener.match_score(resume, job)
    found = [x.lower() for x in result["matching_keywords"]]
    absent = [x.lower() for x in result["missing_keywords"]]
    assert found == sorted(common)
    assert absent == sorted(missing)
    assert set(found).isdisjoint(absent)
    assert set(found + absent) == common | missing
    assert result["score"] == "100.0%"


@pytest.mark.parametrize(
    "vector,expected",
    [
        ([0, 1], "0.0%"),
        ([-1, 0], "0.0%"),
        ([1, 0], "100.0%"),
        ([np.nan, 1], None),
    ],
)
def test_cosine_bounds(models, vector, expected):
    models[1].encode.side_effect = None
    models[1].encode.return_value = np.array([[1, 0], vector])
    if expected is None:
        with pytest.raises(ValueError):
            screener.match_score("Python", "Docker")
    else:
        assert screener.match_score("Python", "Docker")["score"] == expected


@pytest.mark.parametrize("bad", ["", " \t", None, 5, "!!!", "the and"])
def test_invalid_text_precedes_loading(monkeypatch, bad):
    load = Mock(side_effect=AssertionError("accessed models"))
    monkeypatch.setattr(screener, "_load_models", load)
    for fn, args in [
        (screener.predict_role, (bad,)),
        (screener.match_score, (bad, "SQL")),
        (screener.match_score, ("SQL", bad)),
    ]:
        with pytest.raises(ValueError, match="resume_text|job_description"):
            fn(*args)
    load.assert_not_called()


def test_valid_text_without_models_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        screener, "_load_models", Mock(side_effect=RuntimeError("missing"))
    )
    with pytest.raises(RuntimeError, match="missing"):
        screener.predict_role("Python")


def test_recommendation_does_not_infer_missing_experience(models):
    models[1].encode.side_effect = None
    models[1].encode.return_value = np.array([[1, 0], [0, 1]])
    message = screener.match_score("Python", "Docker")["recommendation"]
    assert "Weak match" in message and "experience" in message
    assert "skill gaps detected" not in message


def test_low_vote_probability_warns_even_when_another_class_exceeds_threshold(models):
    models[0].predict_proba.return_value = np.array([[0.7, 0.2, 0.1, 0, 0, 0]])
    result = screener.predict_role("Python")
    assert result["confidence"] == "20.0%"
    assert "Low confidence" in result["warning"]
