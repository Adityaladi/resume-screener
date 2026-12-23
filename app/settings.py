import os
from ipaddress import ip_network
from typing import ClassVar


def _get_bool_env(key: str, default: bool) -> bool:
    """Parse boolean environment variable."""
    value = os.environ.get(key, "").lower()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    return default


def _get_int_env(key: str, default: int) -> int:
    """Parse integer environment variable."""
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


class SecurityConfig:
    """Security configuration loaded from environment."""

    # API Key Authentication
    API_KEY_REQUIRED: bool = _get_bool_env("API_KEY_REQUIRED", True)
    API_KEYS: ClassVar[list[str]] = [
        k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()
    ]
    API_KEY_HEADER: str = os.environ.get("API_KEY_HEADER", "X-API-Key")

    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = _get_bool_env("RATE_LIMIT_ENABLED", True)
    RATE_LIMIT_REQUESTS: int = _get_int_env("RATE_LIMIT_REQUESTS", 100)
    RATE_LIMIT_WINDOW: int = _get_int_env("RATE_LIMIT_WINDOW", 60)  # seconds
    RATE_LIMIT_BY_KEY: bool = _get_bool_env(
        "RATE_LIMIT_BY_KEY", True
    )  # Also limit by API key

    # Only these immediate peers may supply X-Forwarded-For. Invalid CIDRs fail startup.
    TRUSTED_PROXIES = tuple(
        ip_network(value.strip())
        for value in os.environ.get("TRUSTED_PROXIES", "").split(",")
        if value.strip()
    )

    # Input Validation
    MAX_RESUME_TEXT_LENGTH: int = _get_int_env(
        "MAX_RESUME_TEXT_LENGTH", 500_000
    )  # 500KB
    MAX_JOB_DESC_LENGTH: int = _get_int_env("MAX_JOB_DESC_LENGTH", 100_000)  # 100KB
    MAX_FILENAME_LENGTH: int = _get_int_env("MAX_FILENAME_LENGTH", 255)
    MAX_BATCH_FILES: int = _get_int_env("MAX_BATCH_FILES", 50)
    MAX_ZIP_FILES: int = _get_int_env("MAX_ZIP_FILES", 100)
    MAX_ZIP_UNCOMPRESSED: int = _get_int_env(
        "MAX_ZIP_UNCOMPRESSED", 50 * 1024 * 1024
    )  # 50 MiB

    # Logging
    AUDIT_LOG_ENABLED: bool = _get_bool_env("AUDIT_LOG_ENABLED", True)

    # Endpoints that don't require authentication
    PUBLIC_ENDPOINTS: ClassVar[list[str]] = ["/health", "/ready"]
