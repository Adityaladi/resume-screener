"""
app/security.py
---------------
Security module for AI Resume Screener API.

Features:
    - API Key Authentication
    - Rate Limiting (per IP and per API key)
    - Input Validation
    - Request Logging / Audit Trail
    - Security Headers

Configuration via environment variables:
    API_KEY_REQUIRED     - Enable/disable API key auth (default: true in production)
    API_KEYS             - Comma-separated list of valid API keys
    RATE_LIMIT_ENABLED   - Enable/disable rate limiting (default: true)
    RATE_LIMIT_REQUESTS  - Max requests per window (default: 100)
    RATE_LIMIT_WINDOW    - Window in seconds (default: 60)
    TRUSTED_PROXIES      - Comma-separated proxy IPs/CIDRs (default: none)
"""

import hashlib
import hmac
import logging
import secrets
import time
from collections import defaultdict
from collections.abc import Callable
from functools import wraps
from ipaddress import ip_address
from math import ceil
from threading import Lock
from typing import Any

from flask import Flask, Request, Response, jsonify, request

from app.settings import SecurityConfig, _get_bool_env, _get_int_env
from utils.validation import (
    InputValidationError,
    validate_batch_files,
    validate_filename,
    validate_pdf_file,
    validate_text_input,
    validate_zip_file,
)

__all__ = [
    "InputValidationError",
    "RateLimiter",
    "SecurityConfig",
    "_get_bool_env",
    "_get_int_env",
    "add_security_headers",
    "generate_api_key",
    "get_api_key",
    "get_client_ip",
    "get_rate_limiter",
    "init_security",
    "log_request",
    "mask_api_key",
    "rate_limit",
    "require_api_key",
    "security_logger",
    "validate_api_key",
    "validate_batch_files",
    "validate_filename",
    "validate_pdf_file",
    "validate_text_input",
    "validate_zip_file",
]

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════════════════════

# Configure security logger
security_logger = logging.getLogger("security")
if not security_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    security_logger.addHandler(handler)
    security_logger.setLevel(logging.INFO)


# ═══════════════════════════════════════════════════════════════════════════════
# RATE LIMITING
# ═══════════════════════════════════════════════════════════════════════════════


class RateLimiter:
    """
    Thread-safe sliding window rate limiter.

    Tracks requests per identifier (IP or API key) within a time window.
    """

    def __init__(self, max_requests: int = 100, window_seconds: int = 60):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("Rate limit and window must be positive")
        self._next_sweep = 0.0
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    def _cleanup_old_requests(self, identifier: str, now: float) -> None:
        """Remove requests outside the current window."""
        cutoff = now - self.window_seconds
        if now >= self._next_sweep:
            expired = [
                key
                for key, hits in self._requests.items()
                if not hits or hits[-1] <= cutoff
            ]
            for key in expired:
                del self._requests[key]
            self._next_sweep = now + self.window_seconds
        self._requests[identifier] = [
            t for t in self._requests[identifier] if t > cutoff
        ]

    def is_allowed(self, identifier: str) -> tuple[bool, dict[str, Any]]:
        """
        Check if a request is allowed for the given identifier.

        Returns:
            Tuple of (allowed: bool, info: dict with rate limit details)
        """
        with self._lock:
            now = time.time()
            self._cleanup_old_requests(identifier, now)
            current_count = len(self._requests[identifier])

            info = {
                "limit": self.max_requests,
                "remaining": max(0, self.max_requests - current_count - 1),
                "reset": ceil(
                    (self._requests[identifier] or [now])[0] + self.window_seconds
                ),
                "window": self.window_seconds,
            }

            if current_count >= self.max_requests:
                info["remaining"] = 0
                return False, info

            self._requests[identifier].append(now)
            return True, info

    def get_usage(self, identifier: str) -> dict[str, Any]:
        """Get current rate limit usage for an identifier."""
        with self._lock:
            now = time.time()
            self._cleanup_old_requests(identifier, now)
            current_count = len(self._requests[identifier])

            return {
                "limit": self.max_requests,
                "used": current_count,
                "remaining": max(0, self.max_requests - current_count),
                "reset": ceil(
                    (self._requests[identifier] or [now])[0] + self.window_seconds
                ),
            }


# Global rate limiter instance
_limiter_lock = Lock()
_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    """Get or create the global rate limiter."""
    global _rate_limiter
    with _limiter_lock:
        if _rate_limiter is None:
            _rate_limiter = RateLimiter(
                max_requests=SecurityConfig.RATE_LIMIT_REQUESTS,
                window_seconds=SecurityConfig.RATE_LIMIT_WINDOW,
            )
        return _rate_limiter


# ═══════════════════════════════════════════════════════════════════════════════
# API KEY AUTHENTICATION
# ═══════════════════════════════════════════════════════════════════════════════


def _hash_api_key(key: str) -> str:
    """Create a secure hash of an API key for comparison."""
    return hashlib.sha256(key.encode()).hexdigest()


def _constant_time_compare(a: str, b: str) -> bool:
    """Compare strings in constant time to prevent timing attacks."""
    return hmac.compare_digest(a.encode(), b.encode())


def validate_api_key(provided_key: str | None) -> bool:
    """
    Validate an API key against configured keys.

    Uses constant-time comparison to prevent timing attacks.
    """
    if not provided_key or not SecurityConfig.API_KEYS:
        return False
    provided_hash = _hash_api_key(provided_key)
    matched = False
    for valid_key in SecurityConfig.API_KEYS:
        matched |= _constant_time_compare(provided_hash, _hash_api_key(valid_key))
    return matched


def generate_api_key(prefix: str = "ars") -> str:
    """
    Generate a secure API key.

    Format: {prefix}_{random_hex}
    Example: ars_a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4
    """
    random_part = secrets.token_hex(16)
    return f"{prefix}_{random_part}"


# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def get_client_ip(request: Request) -> str:
    """Walk XFF from the right, stopping at the first untrusted hop.

    Trusted proxies must append the observed peer or overwrite the chain.
    Never fall back to a client-controlled X-Real-IP header.
    """
    try:
        peer = ip_address(request.remote_addr or "")
    except ValueError:
        return "unknown"
    if not SecurityConfig.TRUSTED_PROXIES:
        return str(peer)
    address = peer
    for hop in reversed(request.headers.get("X-Forwarded-For", "").split(",")):
        if not any(address in network for network in SecurityConfig.TRUSTED_PROXIES):
            break
        if "%" in hop:
            return str(peer)
        try:
            address = ip_address(hop.strip())
        except ValueError:
            return str(peer)
    return str(address)


def get_api_key(request: Request) -> str | None:
    """Extract API key from request headers."""
    return request.headers.get(SecurityConfig.API_KEY_HEADER)


def mask_api_key(key: str | None) -> str:
    """Legacy display helper. Never emit even partial keys to logs."""
    if not key or len(key) < 12:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIT LOGGING
# ═══════════════════════════════════════════════════════════════════════════════


def log_request(
    request: Request,
    response_status: int,
    api_key: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Audit only safe metadata. Legacy api_key and extra inputs are ignored."""
    if not SecurityConfig.AUDIT_LOG_ENABLED:
        return
    log_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            request.method
            if request.method in {"GET", "POST", "HEAD", "OPTIONS"}
            else "other"
        ),
        "path": request.url_rule.rule if request.url_rule else "unmatched",
        "client_ip": get_client_ip(request),
        "status": response_status,
    }

    # Log at appropriate level based on status
    if response_status >= 500:
        security_logger.error(f"API Request: {log_data}")
    elif response_status >= 400:
        security_logger.warning(f"API Request: {log_data}")
    else:
        security_logger.info(f"API Request: {log_data}")


# ═══════════════════════════════════════════════════════════════════════════════
# FLASK MIDDLEWARE / DECORATORS
# ═══════════════════════════════════════════════════════════════════════════════


def add_security_headers(response: Response) -> Response:
    """Add security headers to response."""
    # Prevent clickjacking
    response.headers["X-Frame-Options"] = "DENY"
    # Prevent MIME type sniffing
    response.headers["X-Content-Type-Options"] = "nosniff"
    # XSS protection (legacy browsers)
    response.headers["X-XSS-Protection"] = "1; mode=block"
    # Referrer policy
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # Content Security Policy
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    # Cache control for sensitive data
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"

    return response


def require_api_key(f: Callable) -> Callable:
    """
    Decorator to require API key authentication.

    Skips authentication for public endpoints.
    """

    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Skip auth for public endpoints
        if request.path in SecurityConfig.PUBLIC_ENDPOINTS:
            return f(*args, **kwargs)

        # Skip if auth not required (development mode)
        if not SecurityConfig.API_KEY_REQUIRED:
            return f(*args, **kwargs)

        if not SecurityConfig.API_KEYS:
            return jsonify(error="API authentication is not configured"), 503
        if not validate_api_key(get_api_key(request)):
            return (
                jsonify(
                    {
                        "error": "Unauthorized",
                        "message": f"Valid API key required in {SecurityConfig.API_KEY_HEADER} header",
                    }
                ),
                401,
            )

        return f(*args, **kwargs)

    return decorated_function


def rate_limit(f: Callable) -> Callable:
    """
    Decorator to apply rate limiting.

    Rate limits by IP address and optionally by API key.
    """

    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Skip if rate limiting disabled
        if not SecurityConfig.RATE_LIMIT_ENABLED:
            return f(*args, **kwargs)

        limiter = get_rate_limiter()
        client_ip = get_client_ip(request)

        # Check IP-based rate limit
        allowed, info = limiter.is_allowed(f"ip:{client_ip}")

        # Also check API key rate limit if enabled and key provided
        if allowed and SecurityConfig.RATE_LIMIT_BY_KEY:
            api_key = get_api_key(request)
            # Never allocate per-key state from arbitrary unauthenticated headers.
            if api_key and validate_api_key(api_key):
                allowed, key_info = limiter.is_allowed(f"key:{_hash_api_key(api_key)}")
                if not allowed or key_info["remaining"] < info["remaining"]:
                    info = key_info

        # Add rate limit headers to response
        def add_rate_limit_headers(response: Response) -> Response:
            response.headers["X-RateLimit-Limit"] = str(info["limit"])
            response.headers["X-RateLimit-Remaining"] = str(info["remaining"])
            response.headers["X-RateLimit-Reset"] = str(info["reset"])
            return response

        if not allowed:
            retry_after = max(1, min(info["window"], info["reset"] - int(time.time())))
            response = jsonify(
                {
                    "error": "Rate limit exceeded",
                    "message": f"Max {info['limit']} requests per {info['window']} seconds",
                    "retry_after": retry_after,
                }
            )
            response.status_code = 429
            response = add_rate_limit_headers(response)
            response.headers["Retry-After"] = str(retry_after)
            return response

        # Execute the function and add headers to response
        response = f(*args, **kwargs)

        # Handle tuple responses (response, status_code)
        if isinstance(response, tuple):
            resp, status = response
            if hasattr(resp, "headers"):
                resp = add_rate_limit_headers(resp)
            return resp, status

        if hasattr(response, "headers"):
            response = add_rate_limit_headers(response)

        return response

    return decorated_function


def init_security(app: Flask) -> None:
    """
    Initialize security features for the Flask app.

    Sets up:
        - Security headers on all responses
        - Request logging
        - Error handlers
    """

    @app.after_request
    def after_request(response: Response) -> Response:
        """Add security headers and log request."""
        response = add_security_headers(response)

        # Log the request
        log_request(request, response.status_code)

        return response

    @app.errorhandler(413)
    def request_entity_too_large(error):
        """Handle file too large errors."""
        return (
            jsonify(
                {
                    "error": "Request too large",
                    "message": "Request exceeds the configured size limit",
                }
            ),
            413,
        )

    @app.errorhandler(429)
    def rate_limit_exceeded(error):
        """Handle rate limit errors."""
        return (
            jsonify(
                {
                    "error": "Rate limit exceeded",
                    "message": "Too many requests, please try again later",
                }
            ),
            429,
        )

    # Log security configuration on startup
    security_logger.info(
        f"Security initialized - API Key Required: {SecurityConfig.API_KEY_REQUIRED}"
    )
    security_logger.info(
        f"Rate Limiting: {SecurityConfig.RATE_LIMIT_ENABLED} "
        f"({SecurityConfig.RATE_LIMIT_REQUESTS} per {SecurityConfig.RATE_LIMIT_WINDOW}s)"
    )

    if SecurityConfig.API_KEY_REQUIRED and not SecurityConfig.API_KEYS:
        security_logger.warning(
            "API_KEY_REQUIRED=true but no API_KEYS configured! "
            "Set API_KEYS environment variable or disable auth with API_KEY_REQUIRED=false"
        )
