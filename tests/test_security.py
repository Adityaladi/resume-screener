"""
tests/test_security.py
----------------------
Comprehensive tests for the security module.

Tests cover:
    - Configuration parsing
    - API Key Authentication
    - Rate Limiting
    - Input Validation
    - Request Helpers
    - Audit Logging
    - Flask Middleware/Decorators
    - Security Headers
"""

import io
import threading
import time
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask, jsonify

# ═══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def reset_security_config(monkeypatch):
    """Isolate the shared settings and limiter without reloading modules."""
    from app import security

    monkeypatch.setattr(security, "_rate_limiter", None)
    for name, value in {
        "API_KEY_REQUIRED": True,
        "API_KEYS": ["test_key_123", "test_key_456"],
        "API_KEY_HEADER": "X-API-Key",
        "RATE_LIMIT_ENABLED": True,
        "RATE_LIMIT_BY_KEY": True,
        "RATE_LIMIT_REQUESTS": 5,
        "RATE_LIMIT_WINDOW": 60,
        "AUDIT_LOG_ENABLED": True,
        "TRUSTED_PROXIES": (),
    }.items():
        monkeypatch.setattr(security.SecurityConfig, name, value)
    return security.SecurityConfig


@pytest.fixture
def security_app(reset_security_config):
    """Create a test Flask app with security features."""
    from app.security import (
        init_security,
        rate_limit,
        require_api_key,
    )

    app = Flask(__name__)
    app.config["TESTING"] = True

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/api/protected")
    @require_api_key
    @rate_limit
    def protected():
        return jsonify({"message": "success"})

    @app.route("/api/rate-limited")
    @rate_limit
    def rate_limited():
        return jsonify({"message": "success"})

    init_security(app)

    return app


@pytest.fixture
def client(security_app):
    """Create a test client."""
    return security_app.test_client()


@pytest.fixture
def valid_pdf_bytes():
    """Create valid PDF file bytes."""
    return b"%PDF-1.4\n%Test PDF content\n%%EOF"


@pytest.fixture
def valid_zip_bytes(valid_pdf_bytes):
    """Create a valid ZIP file with PDFs."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("resume1.pdf", valid_pdf_bytes)
        zf.writestr("resume2.pdf", valid_pdf_bytes)
    return buffer.getvalue()


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestConfiguration:
    """Tests for configuration parsing functions."""

    def test_get_bool_env_true_values(self, monkeypatch):
        """Test parsing 'true' boolean values."""
        from app.security import _get_bool_env

        for value in ["true", "TRUE", "True", "1", "yes", "YES", "on", "ON"]:
            monkeypatch.setenv("TEST_BOOL", value)
            assert _get_bool_env("TEST_BOOL", False) is True

    def test_get_bool_env_false_values(self, monkeypatch):
        """Test parsing 'false' boolean values."""
        from app.security import _get_bool_env

        for value in ["false", "FALSE", "False", "0", "no", "NO", "off", "OFF"]:
            monkeypatch.setenv("TEST_BOOL", value)
            assert _get_bool_env("TEST_BOOL", True) is False

    def test_get_bool_env_default(self, monkeypatch):
        """Test default value when env var not set."""
        from app.security import _get_bool_env

        monkeypatch.delenv("TEST_BOOL_MISSING", raising=False)
        assert _get_bool_env("TEST_BOOL_MISSING", True) is True
        assert _get_bool_env("TEST_BOOL_MISSING", False) is False

    def test_get_bool_env_invalid(self, monkeypatch):
        """Test default value for invalid boolean string."""
        from app.security import _get_bool_env

        monkeypatch.setenv("TEST_BOOL", "invalid")
        assert _get_bool_env("TEST_BOOL", True) is True
        assert _get_bool_env("TEST_BOOL", False) is False

    def test_get_int_env_valid(self, monkeypatch):
        """Test parsing valid integer values."""
        from app.security import _get_int_env

        monkeypatch.setenv("TEST_INT", "42")
        assert _get_int_env("TEST_INT", 0) == 42

        monkeypatch.setenv("TEST_INT", "-10")
        assert _get_int_env("TEST_INT", 0) == -10

    def test_get_int_env_default(self, monkeypatch):
        """Test default value when env var not set."""
        from app.security import _get_int_env

        monkeypatch.delenv("TEST_INT_MISSING", raising=False)
        assert _get_int_env("TEST_INT_MISSING", 100) == 100

    def test_get_int_env_invalid(self, monkeypatch):
        """Test default value for invalid integer string."""
        from app.security import _get_int_env

        monkeypatch.setenv("TEST_INT", "not_a_number")
        assert _get_int_env("TEST_INT", 50) == 50


# ═══════════════════════════════════════════════════════════════════════════════
# API KEY AUTHENTICATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestAPIKeyAuthentication:
    """Tests for API key validation and authentication."""

    def test_generate_api_key_format(self, reset_security_config):
        """Test API key generation format."""
        from app.security import generate_api_key

        key = generate_api_key()
        assert key.startswith("ars_")
        # token_hex(16) produces 32 hex chars, so total is 3 + 1 + 32 = 36
        assert len(key) == 36  # "ars_" (4 chars) + 32 hex chars

    def test_generate_api_key_custom_prefix(self, reset_security_config):
        """Test API key generation with custom prefix."""
        from app.security import generate_api_key

        key = generate_api_key(prefix="custom")
        assert key.startswith("custom_")

    def test_generate_api_key_uniqueness(self, reset_security_config):
        """Test that generated keys are unique."""
        from app.security import generate_api_key

        keys = [generate_api_key() for _ in range(100)]
        assert len(set(keys)) == 100  # All unique

    def test_validate_api_key_valid(self, reset_security_config):
        """Test validation of valid API key."""
        reset_security_config.API_KEYS = ["valid_key_1", "valid_key_2"]

        from app.security import validate_api_key

        assert validate_api_key("valid_key_1") is True
        assert validate_api_key("valid_key_2") is True

    def test_validate_api_key_invalid(self, reset_security_config):
        """Test validation of invalid API key."""
        reset_security_config.API_KEYS = ["valid_key"]

        from app.security import validate_api_key

        assert validate_api_key("invalid_key") is False

    def test_validate_api_key_none(self, reset_security_config):
        """Test validation of None API key."""
        reset_security_config.API_KEYS = ["valid_key"]

        from app.security import validate_api_key

        assert validate_api_key(None) is False

    def test_validate_api_key_empty(self, reset_security_config):
        """Test validation of empty API key."""
        reset_security_config.API_KEYS = ["valid_key"]

        from app.security import validate_api_key

        assert validate_api_key("") is False

    def test_validate_api_key_no_keys_configured(self, reset_security_config):
        """Missing credentials must not enable development mode."""
        reset_security_config.API_KEYS = []

        from app.security import validate_api_key

        assert validate_api_key("any_key") is False

    def test_mask_api_key(self, reset_security_config):
        """Test API key masking for logs."""
        from app.security import mask_api_key

        assert mask_api_key("ars_1234567890abcdef1234567890abcdef") == "ars_...cdef"
        assert mask_api_key("short") == "***"
        assert mask_api_key(None) == "***"
        assert mask_api_key("") == "***"

    def test_constant_time_compare(self, reset_security_config):
        """Test constant-time string comparison."""
        from app.security import _constant_time_compare

        assert _constant_time_compare("abc", "abc") is True
        assert _constant_time_compare("abc", "def") is False
        assert _constant_time_compare("", "") is True


# ═══════════════════════════════════════════════════════════════════════════════
# RATE LIMITING TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestRateLimiting:
    """Tests for rate limiting functionality."""

    def test_rate_limiter_allows_within_limit(self, reset_security_config):
        """Test that requests within limit are allowed."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=5, window_seconds=60)

        for i in range(5):
            allowed, info = limiter.is_allowed("test_ip")
            assert allowed is True
            assert info["remaining"] == 5 - i - 1

    def test_rate_limiter_blocks_over_limit(self, reset_security_config):
        """Test that requests over limit are blocked."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=3, window_seconds=60)

        # Use up the limit
        for _ in range(3):
            limiter.is_allowed("test_ip")

        # 4th request should be blocked
        allowed, info = limiter.is_allowed("test_ip")
        assert allowed is False
        assert info["remaining"] == 0

    def test_rate_limiter_separate_identifiers(self, reset_security_config):
        """Test that different identifiers have separate limits."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=2, window_seconds=60)

        # Use up limit for ip1
        limiter.is_allowed("ip1")
        limiter.is_allowed("ip1")
        allowed, _ = limiter.is_allowed("ip1")
        assert allowed is False

        # ip2 should still be allowed
        allowed, _ = limiter.is_allowed("ip2")
        assert allowed is True

    def test_rate_limiter_window_expiry(self, reset_security_config):
        """Test that requests are allowed after window expires."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=1, window_seconds=1)

        # Use up the limit
        limiter.is_allowed("test_ip")
        allowed, _ = limiter.is_allowed("test_ip")
        assert allowed is False

        # Wait for window to expire
        time.sleep(1.1)

        # Should be allowed now
        allowed, _ = limiter.is_allowed("test_ip")
        assert allowed is True

    def test_rate_limiter_get_usage(self, reset_security_config):
        """Test getting current usage statistics."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=10, window_seconds=60)

        # Make some requests
        for _ in range(3):
            limiter.is_allowed("test_ip")

        usage = limiter.get_usage("test_ip")
        assert usage["limit"] == 10
        assert usage["used"] == 3
        assert usage["remaining"] == 7

    def test_rate_limiter_thread_safety(self, reset_security_config):
        """Test rate limiter under concurrent access."""
        from app.security import RateLimiter

        limiter = RateLimiter(max_requests=100, window_seconds=60)
        results = []

        def make_requests():
            for _ in range(20):
                allowed, _ = limiter.is_allowed("concurrent_ip")
                results.append(allowed)

        threads = [threading.Thread(target=make_requests) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should have 100 allowed, 0 rejected
        assert results.count(True) == 100
        assert results.count(False) == 0

    def test_global_rate_limiter_singleton(self, reset_security_config):
        """Test that get_rate_limiter returns singleton."""
        import app.security as security_module

        security_module._rate_limiter = None

        from app.security import get_rate_limiter

        limiter1 = get_rate_limiter()
        limiter2 = get_rate_limiter()

        assert limiter1 is limiter2


# ═══════════════════════════════════════════════════════════════════════════════
# INPUT VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestInputValidation:
    """Tests for input validation functions."""

    # --- Text Validation ---

    def test_validate_text_input_valid(self, reset_security_config):
        """Test validation of valid text input."""
        from app.security import validate_text_input

        result = validate_text_input("Hello World", "test_field", 100)
        assert result == "Hello World"

    def test_validate_text_input_strips_whitespace(self, reset_security_config):
        """Test that whitespace is stripped."""
        from app.security import validate_text_input

        result = validate_text_input("  Hello World  ", "test_field", 100)
        assert result == "Hello World"

    def test_validate_text_input_none_required(self, reset_security_config):
        """Test validation of None when required."""
        from app.security import InputValidationError, validate_text_input

        with pytest.raises(InputValidationError, match="is required"):
            validate_text_input(None, "test_field", 100)

    def test_validate_text_input_none_optional(self, reset_security_config):
        """Test validation of None when optional."""
        from app.security import validate_text_input

        result = validate_text_input(None, "test_field", 100, allow_empty=True)
        assert result == ""

    def test_validate_text_input_empty_required(self, reset_security_config):
        """Test validation of empty string when required."""
        from app.security import InputValidationError, validate_text_input

        with pytest.raises(InputValidationError, match="cannot be empty"):
            validate_text_input("", "test_field", 100)

    def test_validate_text_input_empty_optional(self, reset_security_config):
        """Test validation of empty string when optional."""
        from app.security import validate_text_input

        result = validate_text_input("", "test_field", 100, allow_empty=True)
        assert result == ""

    def test_validate_text_input_not_string(self, reset_security_config):
        """Test validation of non-string input."""
        from app.security import InputValidationError, validate_text_input

        with pytest.raises(InputValidationError, match="must be a string"):
            validate_text_input(123, "test_field", 100)

    def test_validate_text_input_too_long(self, reset_security_config):
        """Test validation of text exceeding max length."""
        from app.security import InputValidationError, validate_text_input

        with pytest.raises(InputValidationError, match="exceeds maximum length"):
            validate_text_input("a" * 101, "test_field", 100)

    # --- Filename Validation ---

    def test_validate_filename_valid(self, reset_security_config):
        """Test validation of valid filenames."""
        from app.security import validate_filename

        assert validate_filename("resume.pdf") == "resume.pdf"
        assert validate_filename("my-resume_2024.pdf") == "my-resume_2024.pdf"
        assert validate_filename("Resume With Spaces.pdf") == "Resume With Spaces.pdf"

    def test_validate_filename_empty(self, reset_security_config):
        """Test validation of empty filename."""
        from app.security import InputValidationError, validate_filename

        with pytest.raises(InputValidationError, match="Filename is required"):
            validate_filename("")

    def test_validate_filename_strips_path(self, reset_security_config):
        """Test that path components are stripped."""
        from app.security import validate_filename

        assert validate_filename("/path/to/resume.pdf") == "resume.pdf"
        assert validate_filename("C:\\Users\\test\\resume.pdf") == "resume.pdf"

    @pytest.mark.parametrize(
        "path",
        [
            "../safe.pdf",
            r"dir\..\safe.pdf",
            "bad\0/safe.pdf",
            "dir/./safe.pdf",
            "bad;/safe.pdf",
            "dir/safe.pdf\n",
        ],
    )
    def test_reject_unsafe_components_before_basename(
        self, reset_security_config, path
    ):
        from app.security import InputValidationError, validate_filename

        with pytest.raises(InputValidationError):
            validate_filename(path)

    def test_validate_filename_null_byte(self, reset_security_config):
        """Test rejection of filename with null byte."""
        from app.security import InputValidationError, validate_filename

        with pytest.raises(InputValidationError, match="null byte"):
            validate_filename("resume\x00.pdf")

    def test_validate_filename_path_traversal(self, reset_security_config):
        """Test rejection of path traversal attempts."""

        from app.security import InputValidationError, validate_filename

        # ".." alone triggers path traversal check
        with pytest.raises(InputValidationError, match="path traversal"):
            validate_filename("..")

        # "..\\.." pattern with backslashes
        with pytest.raises(InputValidationError, match="path traversal"):
            validate_filename("..\\..")

        # Embedded ".." in filename
        with pytest.raises(InputValidationError, match="path traversal"):
            validate_filename("resume..secret.pdf")

    def test_validate_filename_disallowed_characters(self, reset_security_config):
        """Test rejection of filenames with disallowed characters."""
        from app.security import InputValidationError, validate_filename

        with pytest.raises(InputValidationError, match="disallowed characters"):
            validate_filename("resume<script>.pdf")

        with pytest.raises(InputValidationError, match="disallowed characters"):
            validate_filename("resume;rm -rf.pdf")

    def test_validate_filename_too_long(self, reset_security_config):
        """Test rejection of filename exceeding max length."""
        from app.security import InputValidationError, validate_filename

        with pytest.raises(InputValidationError, match="exceeds maximum length"):
            validate_filename("a" * 300 + ".pdf")

    # --- PDF Validation ---

    def test_validate_pdf_file_valid(self, reset_security_config, valid_pdf_bytes):
        """Test validation of valid PDF file."""
        from app.security import validate_pdf_file

        # Should not raise
        validate_pdf_file(valid_pdf_bytes, "resume.pdf")

    def test_validate_pdf_file_wrong_extension(
        self, reset_security_config, valid_pdf_bytes
    ):
        """Test rejection of non-PDF extension."""
        from app.security import InputValidationError, validate_pdf_file

        with pytest.raises(InputValidationError, match="Only PDF files"):
            validate_pdf_file(valid_pdf_bytes, "resume.doc")

    def test_validate_pdf_file_wrong_magic_bytes(self, reset_security_config):
        """Test rejection of file with wrong magic bytes."""
        from app.security import InputValidationError, validate_pdf_file

        fake_pdf = b"NOT A PDF FILE"

        with pytest.raises(InputValidationError, match="missing PDF signature"):
            validate_pdf_file(fake_pdf, "resume.pdf")

    # --- ZIP Validation ---

    def test_validate_zip_file_valid(self, reset_security_config, valid_zip_bytes):
        """Test validation of valid ZIP file."""
        from app.security import validate_zip_file

        pdf_files = validate_zip_file(valid_zip_bytes, "resumes.zip")
        assert len(pdf_files) == 2
        assert "resume1.pdf" in pdf_files
        assert "resume2.pdf" in pdf_files

    def test_validate_zip_file_wrong_extension(
        self, reset_security_config, valid_zip_bytes
    ):
        """Test rejection of non-ZIP extension."""
        from app.security import InputValidationError, validate_zip_file

        with pytest.raises(InputValidationError, match="Only ZIP files"):
            validate_zip_file(valid_zip_bytes, "resumes.rar")

    def test_validate_zip_file_invalid_format(self, reset_security_config):
        """Test rejection of invalid ZIP file."""
        from app.security import InputValidationError, validate_zip_file

        with pytest.raises(InputValidationError, match="Invalid ZIP file"):
            validate_zip_file(b"not a zip file", "resumes.zip")

    def test_validate_zip_file_no_pdfs(self, reset_security_config):
        """Test rejection of ZIP with no PDFs."""
        from app.security import InputValidationError, validate_zip_file

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("readme.txt", "Hello")

        with pytest.raises(InputValidationError, match="no PDF files"):
            validate_zip_file(buffer.getvalue(), "resumes.zip")

    def test_validate_zip_file_path_traversal(
        self, reset_security_config, valid_pdf_bytes
    ):
        """Test rejection of ZIP with path traversal."""
        from app.security import InputValidationError, validate_zip_file

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("../../../etc/passwd.pdf", valid_pdf_bytes)

        with pytest.raises(InputValidationError, match="Invalid filename in ZIP"):
            validate_zip_file(buffer.getvalue(), "resumes.zip")

    def test_validate_zip_file_too_many_files(
        self, reset_security_config, valid_pdf_bytes
    ):
        """Test rejection of ZIP with too many files."""
        from app.security import InputValidationError, SecurityConfig, validate_zip_file

        # Temporarily set low limit
        original_limit = SecurityConfig.MAX_ZIP_FILES
        SecurityConfig.MAX_ZIP_FILES = 2

        try:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as zf:
                for i in range(5):
                    zf.writestr(f"resume{i}.pdf", valid_pdf_bytes)

            with pytest.raises(InputValidationError, match="too many files"):
                validate_zip_file(buffer.getvalue(), "resumes.zip")
        finally:
            SecurityConfig.MAX_ZIP_FILES = original_limit

    def test_validate_zip_bomb_detection(self, reset_security_config):
        """Test detection of ZIP bomb (high compression ratio)."""
        from app.security import InputValidationError, SecurityConfig, validate_zip_file

        # Create a file with very high compression ratio
        # Repeating data compresses very well
        large_content = b"%PDF-1.4\n" + (b"A" * 10_000_000)  # 10MB of repeated data

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("large.pdf", large_content)

        zip_bytes = buffer.getvalue()

        # If compression ratio > 100, should be rejected
        # This may or may not trigger depending on actual compression
        # Set a very low uncompressed limit to ensure it triggers
        original_limit = SecurityConfig.MAX_ZIP_UNCOMPRESSED
        SecurityConfig.MAX_ZIP_UNCOMPRESSED = 1_000_000  # 1MB limit

        try:
            with pytest.raises(
                InputValidationError, match="too large|compression ratio"
            ):
                validate_zip_file(zip_bytes, "resumes.zip")
        finally:
            SecurityConfig.MAX_ZIP_UNCOMPRESSED = original_limit


# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST HELPERS TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestRequestHelpers:
    """Tests for request helper functions."""

    def test_get_client_ip_direct(self, reset_security_config):
        """Test getting client IP from direct connection."""
        from app.security import get_client_ip

        mock_request = MagicMock()
        mock_request.headers = {}
        mock_request.remote_addr = "192.168.1.1"

        assert get_client_ip(mock_request) == "192.168.1.1"

    @pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Real-IP"])
    def test_ignore_untrusted_forwarding(self, reset_security_config, header):
        from app.security import get_client_ip

        req = MagicMock(remote_addr="127.0.0.1", headers={header: "10.0.0.1"})
        assert get_client_ip(req) == "127.0.0.1"

    @pytest.mark.parametrize(
        ("chain", "expected"),
        [
            ("10.0.0.1, 192.168.1.1", "10.0.0.1"),
            ("10.0.0.1, 203.0.113.8, 192.168.1.1", "203.0.113.8"),
            ("10.0.0.1, invalid", "127.0.0.1"),
            ("fe80::1%bad", "127.0.0.1"),
            ("2001:db8::0001", "2001:db8::1"),
        ],
    )
    def test_trusted_proxy_chain(self, reset_security_config, chain, expected):
        from ipaddress import ip_network

        from app.security import get_client_ip

        reset_security_config.TRUSTED_PROXIES = (
            ip_network("127.0.0.1"),
            ip_network("192.168.1.0/24"),
        )
        req = MagicMock(remote_addr="127.0.0.1", headers={"X-Forwarded-For": chain})
        assert get_client_ip(req) == expected

    def test_get_client_ip_unknown(self, reset_security_config):
        """Test getting client IP when not available."""
        from app.security import get_client_ip

        mock_request = MagicMock()
        mock_request.headers = {}
        mock_request.remote_addr = None

        assert get_client_ip(mock_request) == "unknown"

    def test_get_api_key(self, reset_security_config):
        """Test extracting API key from headers."""
        from app.security import SecurityConfig, get_api_key

        mock_request = MagicMock()
        mock_request.headers = {SecurityConfig.API_KEY_HEADER: "test_key"}

        assert get_api_key(mock_request) == "test_key"


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIT LOGGING TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestAuditLogging:
    """Tests for audit logging functionality."""

    def test_log_request_success(self, reset_security_config):
        """Test logging of successful request."""
        from app.security import log_request, security_logger

        mock_request = MagicMock()
        mock_request.method = "GET"
        mock_request.url_rule.rule = "/api/test"
        mock_request.remote_addr = "192.168.1.1"
        mock_request.headers = {"User-Agent": "TestAgent"}

        with patch.object(security_logger, "info") as mock_info:
            log_request(mock_request, 200, "test_key")
            mock_info.assert_called_once()
            call_args = mock_info.call_args[0][0]
            assert "GET" in call_args
            assert "/api/test" in call_args
            assert "200" in call_args

    def test_log_request_client_error(self, reset_security_config):
        """Test logging of client error request."""
        from app.security import log_request, security_logger

        mock_request = MagicMock()
        mock_request.method = "POST"
        mock_request.url_rule.rule = "/api/test"
        mock_request.remote_addr = "192.168.1.1"
        mock_request.headers = {"User-Agent": "TestAgent"}

        with patch.object(security_logger, "warning") as mock_warning:
            log_request(mock_request, 401, None)
            mock_warning.assert_called_once()

    def test_log_request_server_error(self, reset_security_config):
        """Test logging of server error request."""
        from app.security import log_request, security_logger

        mock_request = MagicMock()
        mock_request.method = "POST"
        mock_request.url_rule.rule = "/api/test"
        mock_request.remote_addr = "192.168.1.1"
        mock_request.headers = {"User-Agent": "TestAgent"}

        with patch.object(security_logger, "error") as mock_error:
            log_request(mock_request, 500, None)
            mock_error.assert_called_once()

    def test_log_request_disabled(self, reset_security_config):
        """Test that logging can be disabled."""
        from app.security import SecurityConfig, log_request, security_logger

        original = SecurityConfig.AUDIT_LOG_ENABLED
        SecurityConfig.AUDIT_LOG_ENABLED = False

        try:
            mock_request = MagicMock()
            mock_request.method = "GET"
            mock_request.url_rule.rule = "/api/test"

            with patch.object(security_logger, "info") as mock_info:
                log_request(mock_request, 200, None)
                mock_info.assert_not_called()
        finally:
            SecurityConfig.AUDIT_LOG_ENABLED = original


# ═══════════════════════════════════════════════════════════════════════════════
# SECURITY HEADERS TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestSecurityHeaders:
    """Tests for security headers."""

    def test_add_security_headers(self, reset_security_config):
        """Test that all security headers are added."""
        from app.security import add_security_headers

        app = Flask(__name__)

        with app.test_request_context():
            from flask import make_response

            response = make_response("test")
            response = add_security_headers(response)

            assert response.headers["X-Frame-Options"] == "DENY"
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert response.headers["X-XSS-Protection"] == "1; mode=block"
            assert (
                response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
            )
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
            assert "no-store" in response.headers["Cache-Control"]
            assert response.headers["Pragma"] == "no-cache"

    def test_security_headers_on_response(self, client):
        """Test that security headers are present on actual responses."""
        response = client.get("/health")

        assert response.headers.get("X-Frame-Options") == "DENY"
        assert response.headers.get("X-Content-Type-Options") == "nosniff"


# ═══════════════════════════════════════════════════════════════════════════════
# FLASK DECORATORS TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestFlaskDecorators:
    """Tests for Flask decorators and middleware."""

    def test_require_api_key_valid_key(self, client):
        """Test access with valid API key."""
        response = client.get("/api/protected", headers={"X-API-Key": "test_key_123"})
        assert response.status_code == 200
        assert response.json["message"] == "success"

    def test_require_api_key_invalid_key(self, client):
        """Test rejection of invalid API key."""
        response = client.get("/api/protected", headers={"X-API-Key": "invalid_key"})
        assert response.status_code == 401
        assert "Unauthorized" in response.json["error"]

    def test_require_api_key_missing_key(self, client):
        """Test rejection when API key is missing."""
        response = client.get("/api/protected")
        assert response.status_code == 401

    def test_require_api_key_public_endpoint(self, client):
        """Test that public endpoints don't require auth."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_rate_limit_within_limit(self, client):
        """Test requests within rate limit."""
        for i in range(5):
            response = client.get("/api/rate-limited")
            assert response.status_code == 200
            assert "X-RateLimit-Remaining" in response.headers

    def test_rate_limit_exceeded(self, client):
        """Test rate limit exceeded response."""
        # Make requests until limit exceeded
        for _ in range(5):
            client.get("/api/rate-limited")

        # Next request should be rate limited
        response = client.get("/api/rate-limited")
        assert response.status_code == 429
        assert "Rate limit exceeded" in response.json["error"]
        assert "retry_after" in response.json

    def test_rate_limit_headers(self, client):
        """Test rate limit headers are present."""
        response = client.get("/api/rate-limited")

        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers

    def test_rate_limit_disabled(self, reset_security_config):
        """Test that rate limiting can be disabled."""
        reset_security_config.RATE_LIMIT_ENABLED = False
        reset_security_config.API_KEY_REQUIRED = False

        from app.security import init_security, rate_limit

        app = Flask(__name__)
        app.config["TESTING"] = True

        @app.route("/unlimited")
        @rate_limit
        def unlimited():
            return jsonify({"message": "success"})

        init_security(app)
        client = app.test_client()

        # Should allow unlimited requests
        for _ in range(100):
            response = client.get("/unlimited")
            assert response.status_code == 200

    def test_api_key_disabled(self, reset_security_config):
        """Test that API key auth can be disabled."""
        reset_security_config.API_KEY_REQUIRED = False
        reset_security_config.RATE_LIMIT_ENABLED = False

        from app.security import init_security, require_api_key

        app = Flask(__name__)
        app.config["TESTING"] = True

        @app.route("/open")
        @require_api_key
        def open_endpoint():
            return jsonify({"message": "success"})

        init_security(app)
        client = app.test_client()

        # Should allow without API key
        response = client.get("/open")
        assert response.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════════
# INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestSecurityIntegration:
    """Integration tests for security features working together."""

    def test_full_security_flow(self, client):
        """Test complete security flow: auth + rate limiting + headers."""
        # Valid request
        response = client.get("/api/protected", headers={"X-API-Key": "test_key_123"})

        assert response.status_code == 200

        # Check security headers
        assert response.headers.get("X-Frame-Options") == "DENY"

        # Check rate limit headers
        assert response.headers.get("X-RateLimit-Limit") == "5"

    def test_auth_before_rate_limit(self, client):
        """Test that auth is checked before rate limiting."""
        # Make requests with invalid key
        for _ in range(10):
            response = client.get("/api/protected", headers={"X-API-Key": "invalid"})
            # Should get 401, not 429
            assert response.status_code == 401

    def test_error_handler_413(self, security_app):
        """Test file too large error handler."""
        security_app.config["MAX_CONTENT_LENGTH"] = 100  # 100 bytes
        client = security_app.test_client()

        @security_app.post("/upload")
        def upload():
            from flask import request

            return request.get_data()

        response = client.post("/upload", data=b"x" * 101)
        assert response.status_code == 413
        assert response.json["error"] == "Request too large"
        assert "10MB" not in response.json["message"]

    def test_init_security_logging(self, reset_security_config):
        """Test that init_security logs configuration."""
        reset_security_config.API_KEY_REQUIRED = True
        reset_security_config.API_KEYS = []

        from app.security import init_security, security_logger

        app = Flask(__name__)

        with (
            patch.object(security_logger, "info") as mock_info,
            patch.object(security_logger, "warning") as mock_warning,
        ):
            init_security(app)

            # Should log configuration
            assert mock_info.call_count >= 2
            # Should warn about missing API keys
            mock_warning.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH FILE VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchValidation:
    """Tests for batch file validation."""

    def test_validate_batch_files_valid(self, reset_security_config, valid_pdf_bytes):
        """Test validation of valid batch files."""
        from app.security import validate_batch_files

        mock_file1 = MagicMock()
        mock_file1.filename = "resume1.pdf"
        mock_file1.read.return_value = valid_pdf_bytes

        mock_file2 = MagicMock()
        mock_file2.filename = "resume2.pdf"
        mock_file2.read.return_value = valid_pdf_bytes

        result = validate_batch_files([mock_file1, mock_file2])
        assert len(result) == 2
        assert result[0][0] == "resume1.pdf"
        assert result[1][0] == "resume2.pdf"

    def test_validate_batch_files_empty(self, reset_security_config):
        """Test validation of empty batch."""
        from app.security import InputValidationError, validate_batch_files

        with pytest.raises(InputValidationError, match="No files provided"):
            validate_batch_files([])

    def test_validate_batch_files_too_many(
        self, reset_security_config, valid_pdf_bytes
    ):
        """Test validation of batch exceeding limit."""
        from app.security import (
            InputValidationError,
            SecurityConfig,
            validate_batch_files,
        )

        original = SecurityConfig.MAX_BATCH_FILES
        SecurityConfig.MAX_BATCH_FILES = 2

        try:
            mock_files = []
            for i in range(5):
                mock_file = MagicMock()
                mock_file.filename = f"resume{i}.pdf"
                mock_file.read.return_value = valid_pdf_bytes
                mock_files.append(mock_file)

            with pytest.raises(InputValidationError, match="Too many files"):
                validate_batch_files(mock_files)
        finally:
            SecurityConfig.MAX_BATCH_FILES = original

    def test_validate_batch_files_skips_empty_filename(
        self, reset_security_config, valid_pdf_bytes
    ):
        """Test that files without filename are skipped."""
        from app.security import validate_batch_files

        mock_file1 = MagicMock()
        mock_file1.filename = "resume1.pdf"
        mock_file1.read.return_value = valid_pdf_bytes

        mock_file2 = MagicMock()
        mock_file2.filename = ""  # Empty filename

        mock_file3 = MagicMock()
        mock_file3.filename = None  # No filename

        result = validate_batch_files([mock_file1, mock_file2, mock_file3])
        assert len(result) == 1
        assert result[0][0] == "resume1.pdf"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "dummy"}])
def test_fail_closed_missing_server_keys(client, reset_security_config, headers):
    reset_security_config.API_KEYS = []
    response = client.get("/api/protected", headers=headers)
    assert response.status_code == 503
    assert "configur" in response.json["error"].lower()
    assert client.get("/health").status_code == 200


def test_audit_excludes_untrusted_fields(client, caplog):
    from flask import request

    from app.security import log_request

    marker = "private-file.pdf"
    client.get("/" + marker, headers={"User-Agent": marker, "X-API-Key": marker})
    with client.application.test_request_context("/health"):
        log_request(request, 200, marker, {"name": marker})
    assert "API Request" in caplog.text
    assert marker not in caplog.text
    assert "priv..." not in caplog.text


def test_mask_collisions_do_not_merge_key_limits(client, reset_security_config):
    from app.security import RateLimiter

    first, second = reset_security_config.API_KEYS = [
        "demo-alpha-same",
        "demo-bravo-same",
    ]
    with patch("app.security._rate_limiter", RateLimiter(1, 60)):
        for i, (key, expected) in enumerate(
            [(first, 200), (second, 200), (first, 429)], start=1
        ):
            response = client.get(
                "/api/protected",
                headers={"X-API-Key": key},
                environ_overrides={"REMOTE_ADDR": f"192.0.2.{i}"},
            )
            assert response.status_code == expected
            if expected == 429:
                assert (
                    int(response.headers["Retry-After"])
                    == response.json["retry_after"]
                    > 0
                )


def test_spoofed_headers_cannot_evade_limit(client):
    for i in range(6):
        response = client.get(
            "/api/rate-limited", headers={"X-Forwarded-For": f"192.0.2.{i}"}
        )
        assert response.status_code == (200 if i < 5 else 429)


@pytest.mark.parametrize(("limit", "window"), [(0, 60), (5, 0), (-1, 5), (5, -1)])
def test_limiter_rejects_nonpositive_limits(limit, window):
    from app.security import RateLimiter

    with pytest.raises(ValueError, match="positive"):
        RateLimiter(limit, window)


def test_limiter_reclaims_expired_peers_and_preserves_reset():
    from app.security import RateLimiter

    limiter = RateLimiter(1, 60)
    with patch("app.security.time.time", side_effect=[100, 110, 160]):
        assert limiter.is_allowed("first")[0]
        allowed, info = limiter.is_allowed("first")
        assert not allowed and info["reset"] == 160
        assert limiter.is_allowed("second")[0]
        assert "first" not in limiter._requests


def test_batch_read_error_is_sanitized():
    from app.security import InputValidationError, validate_batch_files

    upload = MagicMock(filename="private.pdf")
    upload.read.side_effect = OSError("private.pdf: confidential detail")
    with pytest.raises(InputValidationError) as caught:
        validate_batch_files([upload])
    assert "private.pdf" not in str(caught.value)
    assert "confidential" not in str(caught.value)
