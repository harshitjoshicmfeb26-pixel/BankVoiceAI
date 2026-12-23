import logging
import os
from typing import Optional

from fastapi import HTTPException, Request

from audit import extract_client_ip, record_audit_event
from state_store import get_state_store

_logger = logging.getLogger("bankvoiceai.ratelimit")

DEFAULT_LOGIN_RATE_LIMIT_MAX = 10
DEFAULT_LOGIN_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes
DEFAULT_FACE_LOGIN_RATE_LIMIT_MAX = 10
DEFAULT_FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes
DEFAULT_PAYMENT_APPROVAL_RATE_LIMIT_MAX = 20
DEFAULT_PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes

DEFAULT_IP_AUTH_RATE_LIMIT_MAX = 30
DEFAULT_IP_AUTH_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes
DEFAULT_IP_FORGOT_PASSWORD_RATE_LIMIT_MAX = 10
DEFAULT_IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes
DEFAULT_IP_REGISTER_RATE_LIMIT_MAX = 10
DEFAULT_IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS = 3600  # 1 hour

RATE_LIMIT_MESSAGE = "Too many attempts. Please wait a few minutes and try again."


def _load_positive_int_env(env_name: str, default_value: int) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default_value
    try:
        val = int(raw)
    except ValueError:
        _logger.warning("Invalid %s=%r; falling back to %d", env_name, raw, default_value)
        return default_value
    if val <= 0:
        _logger.warning("Out-of-range %s=%r (must be > 0); falling back to %d", env_name, raw, default_value)
        return default_value
    return val


LOGIN_RATE_LIMIT_MAX = _load_positive_int_env("LOGIN_RATE_LIMIT_MAX", DEFAULT_LOGIN_RATE_LIMIT_MAX)
LOGIN_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "LOGIN_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_LOGIN_RATE_LIMIT_WINDOW_SECONDS,
)

FACE_LOGIN_RATE_LIMIT_MAX = _load_positive_int_env(
    "FACE_LOGIN_RATE_LIMIT_MAX",
    DEFAULT_FACE_LOGIN_RATE_LIMIT_MAX,
)
FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS,
)

PAYMENT_APPROVAL_RATE_LIMIT_MAX = _load_positive_int_env(
    "PAYMENT_APPROVAL_RATE_LIMIT_MAX",
    DEFAULT_PAYMENT_APPROVAL_RATE_LIMIT_MAX,
)
PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS,
)

IP_AUTH_RATE_LIMIT_MAX = _load_positive_int_env(
    "IP_AUTH_RATE_LIMIT_MAX",
    DEFAULT_IP_AUTH_RATE_LIMIT_MAX,
)
IP_AUTH_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "IP_AUTH_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_IP_AUTH_RATE_LIMIT_WINDOW_SECONDS,
)

IP_FORGOT_PASSWORD_RATE_LIMIT_MAX = _load_positive_int_env(
    "IP_FORGOT_PASSWORD_RATE_LIMIT_MAX",
    DEFAULT_IP_FORGOT_PASSWORD_RATE_LIMIT_MAX,
)
IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS,
)

IP_REGISTER_RATE_LIMIT_MAX = _load_positive_int_env(
    "IP_REGISTER_RATE_LIMIT_MAX",
    DEFAULT_IP_REGISTER_RATE_LIMIT_MAX,
)
IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS = _load_positive_int_env(
    "IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS",
    DEFAULT_IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS,
)


def enforce_ip_rate_limit(
    *,
    bucket: str,
    limit: int,
    window_seconds: int,
    endpoint: str,
    username: Optional[str] = None,
    channel: Optional[str] = None,
    request: Optional[Request] = None,
) -> None:
    """
    Increment the per-IP rate limit counter in the active state store and raise HTTP 429
    with Retry-After when the limit is exceeded.
    """
    client_ip = extract_client_ip(request) or "unknown"
    allowed, retry_after = get_state_store().hit_rate_limit(
        bucket=bucket,
        subject=client_ip,
        limit=limit,
        window_seconds=window_seconds,
    )
    if not allowed:
        _logger.warning(
            "IP rate limit exceeded endpoint=%s bucket=%s retry_after=%ds",
            endpoint,
            bucket,
            retry_after,
        )
        record_audit_event(
            "rate_limited",
            username=(username or None),
            channel=channel,
            request=request,
            details={"endpoint": endpoint, "scope": "ip", "retry_after": retry_after},
        )
        raise HTTPException(
            status_code=429,
            detail=RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )


def enforce_rate_limit(
    *,
    bucket: str,
    username: str,
    limit: int,
    window_seconds: int,
    endpoint: str,
    channel: Optional[str] = None,
    request: Optional[Request] = None,
) -> None:
    """
    Increment the per-user rate limit counter and raise HTTP 429 with Retry-After
    when limit is exceeded.
    """
    allowed, retry_after = get_state_store().hit_rate_limit(
        bucket=bucket,
        subject=username,
        limit=limit,
        window_seconds=window_seconds,
    )
    if not allowed:
        _logger.warning(
            "Rate limit exceeded endpoint=%s user='%s' retry_after=%ds",
            endpoint,
            (username or "").lower().strip(),
            retry_after,
        )
        record_audit_event(
            "rate_limited",
            username=username,
            channel=channel,
            request=request,
            details={"endpoint": endpoint, "retry_after": retry_after},
        )
        raise HTTPException(
            status_code=429,
            detail=RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )
