import json
import logging
import os
from typing import Any, Optional

from fastapi import Request
from sqlalchemy import text

from database import engine

_audit_logger = logging.getLogger("bankvoiceai.audit")

_FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "mpin",
        "entered_mpin",
        "password",
        "new_password",
        "security_answer",
        "entered_answer",
        "answer",
        "token",
        "access_token",
        "refresh_token",
        "jwt",
        "authorization",
        "face_image",
        "face_image_base64",
        "image",
        "frames",
        "face_embedding",
        "embedding",
        "embeddings",
        "voice_audio_base64",
        "secret",
    }
)

_FORBIDDEN_SUFFIXES = (
    "_mpin",
    "_password",
    "_answer",
    "_token",
    "_image",
    "_embedding",
    "_embeddings",
)


def _is_forbidden_key(key: str) -> bool:
    k_lower = str(key).lower().strip()
    if k_lower in _FORBIDDEN_EXACT_KEYS:
        return True
    return k_lower.endswith(_FORBIDDEN_SUFFIXES)


def sanitize_audit_details(value: Any) -> Any:
    """Recursively remove forbidden credential/biometric keys before storing audit JSONB."""
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            if _is_forbidden_key(k):
                continue
            cleaned[str(k)] = sanitize_audit_details(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_audit_details(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def is_trusted_proxy() -> bool:
    """Return True only when TRUSTED_PROXY is explicitly enabled (e.g. behind Nginx)."""
    return os.getenv("TRUSTED_PROXY", "").strip().lower() in {"1", "true", "yes", "on"}


def extract_client_ip(request: Optional[Request]) -> Optional[str]:
    """Read client IP from X-Forwarded-For ONLY when TRUSTED_PROXY=true, else socket address."""
    if request is None:
        return None
    try:
        if is_trusted_proxy():
            forwarded_for = request.headers.get("x-forwarded-for") or request.headers.get("X-Forwarded-For")
            if forwarded_for:
                first_ip = forwarded_for.split(",")[0].strip()
                if first_ip:
                    return first_ip[:64]
        if request.client and request.client.host:
            return str(request.client.host)[:64]
    except Exception:
        return None
    return None


def record_audit_event(
    event_type: str,
    *,
    username: Optional[str] = None,
    channel: Optional[str] = None,
    client_ip: Optional[str] = None,
    request: Optional[Request] = None,
    details: Optional[dict] = None,
) -> None:
    """
    Append an immutable audit row to audit_event in an isolated transaction.
    Never raises on DB errors and strips forbidden credential/biometric keys.
    """
    try:
        uname = username.lower().strip() if isinstance(username, str) and username.strip() else None
        resolved_ip = client_ip or extract_client_ip(request)
        clean_details = sanitize_audit_details(details or {})
        details_json = json.dumps(clean_details)

        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO audit_event (username, event_type, channel, client_ip, details) "
                    "VALUES (:username, :event_type, :channel, :client_ip, CAST(:details AS jsonb))"
                ),
                {
                    "username": uname,
                    "event_type": event_type,
                    "channel": channel,
                    "client_ip": resolved_ip,
                    "details": details_json,
                },
            )
    except Exception as exc:
        _audit_logger.warning("Failed to record audit event %s: %s", event_type, exc)
