"""
tests/test_app_security_integration.py
--------------------------------------
Tests for security module integration into Flask API.

Covers:
    - API key authentication on protected endpoints
    - Rate limiting behavior
    - Security headers on responses
    - Public endpoints bypass auth
"""

import pytest

from app import security
from app.settings import SecurityConfig


@pytest.fixture(autouse=True)
def setup_security_env(monkeypatch):
    """Use isolated settings, with no dependency on the host's credentials."""
    monkeypatch.setattr(SecurityConfig, "API_KEY_REQUIRED", True)
    monkeypatch.setattr(SecurityConfig, "API_KEYS", ["test_key_123", "test_key_456"])
    monkeypatch.setattr(SecurityConfig, "API_KEY_HEADER", "X-API-Key")
    monkeypatch.setattr(SecurityConfig, "TRUSTED_PROXIES", ())
    monkeypatch.setattr(SecurityConfig, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(SecurityConfig, "RATE_LIMIT_REQUESTS", 10)
    monkeypatch.setattr(SecurityConfig, "RATE_LIMIT_WINDOW", 60)
    monkeypatch.setattr(security, "_rate_limiter", None)


@pytest.fixture
def client(monkeypatch):
    """Exercise real routing and security without loading inference assets."""
    from app import app as api
    from utils import screener

    monkeypatch.setitem(api.app.config, "TESTING", True)
    monkeypatch.setattr(
        api, "predict_role", lambda text: {"predicted_role": "TECHNOLOGY"}
    )
    monkeypatch.setattr(api, "match_score", lambda text, job: {"score": "50%"})
    monkeypatch.setattr(screener, "ensure_ready", lambda: 15)
    with api.app.test_client() as client:
        yield client


@pytest.fixture
def valid_api_key():
    """Return a valid API key for testing."""
    return "test_key_123"


class TestApiKeyAuthentication:
    """Test API key authentication on protected endpoints."""

    def test_predict_without_api_key_returns_401(self, client):
        """Test that /predict endpoint requires API key."""
        response = client.post(
            "/predict", json={"resume_text": "Python developer with 5 years experience"}
        )
        assert response.status_code == 401
        assert "Unauthorized" in response.json.get("error", "")

    def test_predict_with_invalid_api_key_returns_401(self, client):
        """Test that /predict rejects invalid API key."""
        response = client.post(
            "/predict",
            json={"resume_text": "Python developer"},
            headers={"X-API-Key": "invalid_key"},
        )
        assert response.status_code == 401

    def test_predict_with_valid_api_key_succeeds(self, client):
        """Test that /predict works with valid API key."""
        response = client.post(
            "/predict",
            json={"resume_text": "Python developer with 5 years experience in Django"},
            headers={"X-API-Key": "test_key_123"},
        )
        assert response.status_code == 200
        assert response.json["predicted_role"] == "TECHNOLOGY"

    def test_match_without_api_key_returns_401(self, client):
        """Test that /match endpoint requires API key."""
        response = client.post(
            "/match",
            json={
                "resume_text": "Python developer",
                "job_description": "Looking for Python developer",
            },
        )
        assert response.status_code == 401

    def test_match_with_valid_api_key_succeeds(self, client):
        """Test that /match works with valid API key."""
        response = client.post(
            "/match",
            json={
                "resume_text": "Python developer with Django experience",
                "job_description": "Looking for Python developer",
            },
            headers={"X-API-Key": "test_key_123"},
        )
        assert response.status_code == 200
        assert response.json["score"] == "50%"


class TestPublicEndpoints:
    """Test that public endpoints don't require authentication."""

    def test_health_endpoint_no_auth_required(self, client):
        """Test that /health endpoint doesn't require auth."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json.get("status") == "ok"


class TestSecurityHeaders:
    """Test that security headers are present on responses."""

    def test_security_headers_on_health(self, client):
        """Test security headers are added to responses."""
        response = client.get("/health")

        assert "X-Frame-Options" in response.headers
        assert response.headers["X-Frame-Options"] == "DENY"

        assert "X-Content-Type-Options" in response.headers
        assert response.headers["X-Content-Type-Options"] == "nosniff"

    def test_security_headers_on_error_response(self, client):
        """Test security headers present even on error responses."""
        response = client.post("/predict", json={"resume_text": "test"})
        # Should be 401 (no auth) but still have security headers
        assert "X-Frame-Options" in response.headers


class TestRateLimiting:
    """Test rate limiting behavior."""

    def test_rate_limit_headers_present(self, client, valid_api_key):
        """Test that rate limit headers are included in response for rate-limited endpoints."""
        # Use /predict endpoint which has @rate_limit decorator
        # Send a valid request with API key to get past auth
        response = client.post(
            "/predict",
            json={"resume_text": "Software engineer with Python experience"},
            headers={"X-API-Key": valid_api_key},
        )

        # Response should include rate limit headers
        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers


@pytest.mark.parametrize("route", ["/predict", "/match", "/batch", "/monitoring/drift"])
def test_server_keys_missing(client, monkeypatch, route):
    monkeypatch.setattr(SecurityConfig, "API_KEYS", [])
    send = client.get if route == "/monitoring/drift" else client.post
    response = send(route, headers={"X-API-Key": "dummy"})
    assert response.status_code == 503
    assert "configur" in response.json["error"].lower()
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_custom_header_and_explicit_local_mode(client, monkeypatch, valid_api_key):
    monkeypatch.setattr(SecurityConfig, "API_KEY_HEADER", "X-Screener-Key")
    data = {"resume_text": "Python developer with five years of experience"}
    assert (
        client.post(
            "/predict", json=data, headers={"X-API-Key": valid_api_key}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/predict", json=data, headers={"X-Screener-Key": valid_api_key}
        ).status_code
        == 200
    )
    monkeypatch.setattr(SecurityConfig, "API_KEY_REQUIRED", False)
    monkeypatch.setattr(SecurityConfig, "API_KEYS", [])
    assert client.post("/predict", json=data).status_code == 200


def test_invalid_keys_share_peer_quota(client):
    for i in range(11):
        response = client.post(
            "/predict",
            headers={"X-Forwarded-For": f"192.0.2.{i}", "X-API-Key": f"invalid-{i}"},
        )
        assert response.status_code == (401 if i < 10 else 429)
    assert list(security.get_rate_limiter()._requests) == ["ip:127.0.0.1"]
