"""Exercise request construction and error handling without a live server."""

from unittest.mock import Mock

import pytest
import requests


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://localhost:5000/")
    monkeypatch.setenv("API_CLIENT_KEY", "synthetic")
    monkeypatch.setenv("API_KEYS", "server-only")
    monkeypatch.delenv("API_KEY_REQUIRED", raising=False)
    monkeypatch.delenv("API_KEY_HEADER", raising=False)
    send = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(requests, "post", send)
    return send


def test_pasted_text_default_header(post):
    from app import api_client

    post.return_value.json.return_value = {
        "predicted_role": "Developer",
        "confidence": "51%",
        "top_3": [],
    }
    assert api_client.submit("predict", text="Synthetic resume")["confidence"] == "51%"
    post.assert_called_once_with(
        "http://localhost:5000/predict",
        json={"resume_text": "Synthetic resume"},
        headers={"X-API-Key": "synthetic"},
        timeout=30,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [None],
        [{"requirement": 42}],
        [
            {
                "requirement": "Use SQL.",
                "status": "insufficient evidence",
                "start": 0,
                "end": 9,
                "evidence": "Used SQL.",
            }
        ],
    ],
)
def test_malformed_review_rejected(post, rows):
    from app import api_client

    post.return_value.json.return_value = {
        "score": "50%",
        "recommendation": "Review",
        "matching_keywords": [],
        "missing_keywords": [],
        "requirements": rows,
    }
    with pytest.raises(api_client.APIError, match="invalid requirement"):
        api_client.submit(
            "match", text="Used SQL.", job="Use SQL.", include_evidence=True
        )


def test_unverifiable_citation_rejected(post):
    from app import api_client

    post.return_value.json.return_value = {
        "score": "50%",
        "recommendation": "Review",
        "matching_keywords": [],
        "missing_keywords": [],
        "requirements": [
            {
                "requirement": "Use SQL.",
                "evidence": "Used SQL.",
                "start": 0,
                "end": 9,
                "status": "evidenced",
            }
        ],
    }
    with pytest.raises(api_client.APIError, match="invalid requirement"):
        api_client.submit(
            "match", text="Used Git.", job="Use SQL.", include_evidence=True
        )


def test_missing_key_fails_closed_unless_disabled(post, monkeypatch):
    from app import api_client

    monkeypatch.delenv("API_CLIENT_KEY")
    with pytest.raises(api_client.APIError, match="API_CLIENT_KEY"):
        api_client.submit("predict", text="Synthetic")
    post.assert_not_called()
    monkeypatch.setenv("API_KEY_REQUIRED", "false")
    post.return_value.json.return_value = {
        "predicted_role": "Developer",
        "confidence": "51%",
        "top_3": [],
    }
    api_client.submit("predict", text="Synthetic")
    assert post.call_args.kwargs["headers"] == {}


@pytest.mark.parametrize("status", [400, 401, 413, 429, 503, 504])
def test_http_errors_are_sanitized(post, status):
    from app import api_client

    post.return_value.status_code = status
    post.return_value.json.return_value = {"error": "private detail"}
    with pytest.raises(api_client.APIError, match=str(status)) as error:
        api_client.submit("predict", text="Synthetic")
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "exception, message",
    [
        (requests.Timeout("private"), "timed out"),
        (requests.ConnectionError("private"), "unreachable"),
    ],
)
def test_transport_failure(post, exception, message):
    from app import api_client

    post.side_effect = exception
    with pytest.raises(api_client.APIError, match=message) as error:
        api_client.submit("predict", text="Synthetic")
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "route, body",
    [
        ("predict", ValueError("private")),
        ("predict", []),
        ("predict", {"predicted_role": "Dev", "confidence": "101%", "top_3": []}),
        ("predict", {"predicted_role": "Dev", "confidence": "30%", "top_3": [{}]}),
        (
            "match",
            {
                "score": "NaN%",
                "matching_keywords": [],
                "missing_keywords": [],
                "recommendation": "Test",
            },
        ),
        (
            "batch",
            {
                "results": [{}],
                "sorted_by_score": [{"match_score": "0%"}],
                "successful": 1,
                "failed": 0,
            },
        ),
    ],
)
def test_bad_response(post, route, body):
    from app import api_client

    post.return_value.json.side_effect = [body]
    with pytest.raises(api_client.APIError, match="invalid response"):
        api_client.submit(route, job="Job", upload=("sample.zip", b"sample"))
