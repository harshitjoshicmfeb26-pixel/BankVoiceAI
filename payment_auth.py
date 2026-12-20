import datetime
import logging
import math
import os
import time
from typing import Optional

from fastapi import HTTPException
from sqlmodel import Session, select

import face_verification
from models import TransactionTable, UserTable
from state_store import get_state_store
from utils import FACE_MAX_FAILURES, is_face_locked, register_face_failure

_logger = logging.getLogger("bankvoiceai.payment_auth")

DEFAULT_FACE_ONLY_MAX_PER_TX = 5000.0
DEFAULT_FACE_ONLY_ROLLING_CAP = 10000.0
DEFAULT_PENDING_TRANSFER_TTL_SECONDS = 180
DEFAULT_PENDING_FACE_MAX_FAILURES = 3


def _load_positive_float_env(env_name: str, default_value: float) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default_value
    try:
        value = float(raw)
    except ValueError:
        _logger.warning("Invalid %s=%r; falling back to %.2f", env_name, raw, default_value)
        return default_value
    if not math.isfinite(value) or value <= 0.0:
        _logger.warning("Out-of-range %s=%r (must be > 0); falling back to %.2f", env_name, raw, default_value)
        return default_value
    return value


def _load_positive_int_env(env_name: str, default_value: int) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default_value
    try:
        value = int(raw)
    except ValueError:
        _logger.warning("Invalid %s=%r; falling back to %d", env_name, raw, default_value)
        return default_value
    if value <= 0:
        _logger.warning("Out-of-range %s=%r (must be > 0); falling back to %d", env_name, raw, default_value)
        return default_value
    return value


FACE_ONLY_MAX_PER_TX = _load_positive_float_env("FACE_ONLY_MAX_PER_TX", DEFAULT_FACE_ONLY_MAX_PER_TX)
FACE_ONLY_ROLLING_CAP = _load_positive_float_env("FACE_ONLY_ROLLING_CAP", DEFAULT_FACE_ONLY_ROLLING_CAP)
PENDING_TRANSFER_TTL_SECONDS = _load_positive_int_env(
    "PENDING_TRANSFER_TTL_SECONDS",
    DEFAULT_PENDING_TRANSFER_TTL_SECONDS,
)
PENDING_FACE_MAX_FAILURES = _load_positive_int_env(
    "PENDING_FACE_MAX_FAILURES",
    DEFAULT_PENDING_FACE_MAX_FAILURES,
)

_MPIN_AUTH_METHODS = {"mpin", "face+mpin"}


class PaymentFaceError(Exception):
    """HTTP error carrying an explicit machine-readable face failure code alongside detail."""

    def __init__(self, status_code: int, detail: str, code: str) -> None:
        self.status_code = status_code
        self.detail = detail
        self.code = code
        super().__init__(detail)


def compute_face_only_rolling_total(session: Session, username: str, now: Optional[datetime.datetime] = None) -> float:
    """
    Sums face-only approved debit transfers in the last 24 hours, counted only
    since the user's most recent MPIN-approved transfer ('mpin' or 'face+mpin').
    TransactionTable.date stores local '%Y-%m-%d %H:%M' strings.
    """
    username_clean = (username or "").lower().strip()
    if not username_clean:
        return 0.0

    current_dt = now or datetime.datetime.now()
    cutoff_str = (current_dt - datetime.timedelta(hours=24)).strftime("%Y-%m-%d %H:%M")

    recent_debits = session.exec(
        select(TransactionTable)
        .where(
            TransactionTable.username == username_clean,
            TransactionTable.type.ilike("debit"),
            TransactionTable.date >= cutoff_str,
        )
        .order_by(TransactionTable.date.desc(), TransactionTable.id.desc())
    ).all()

    rolling_total = 0.0
    for tx in recent_debits:
        method = (tx.auth_method or "").lower().strip()
        if method in _MPIN_AUTH_METHODS:
            break
        if method == "face":
            rolling_total += float(tx.amount)

    return rolling_total


def get_face_only_rolling_status(session: Session, username: str) -> dict:
    """Returns current 24h face-only rolling total, per-tx max, cap, and remaining allowance."""
    rolling_total = compute_face_only_rolling_total(session, username)
    face_only_max = float(FACE_ONLY_MAX_PER_TX)
    face_only_cap = float(FACE_ONLY_ROLLING_CAP)
    remaining = round(max(0.0, face_only_cap - rolling_total), 2)
    return {
        "rolling_total": round(rolling_total, 2),
        "face_only_max": face_only_max,
        "face_only_cap": face_only_cap,
        "face_only_remaining": remaining,
    }


def evaluate_approval(session: Session, username: str, amount: float) -> dict:
    """
    Evaluates approval requirements for a transfer:
      - required: 'face' or 'face+mpin'
      - reason: None | 'over_per_tx' | 'over_rolling_cap'
      - rolling_total, face_only_max, face_only_cap, face_only_remaining
    """
    rolling_total = compute_face_only_rolling_total(session, username)
    face_only_max = float(FACE_ONLY_MAX_PER_TX)
    face_only_cap = float(FACE_ONLY_ROLLING_CAP)
    remaining = round(max(0.0, face_only_cap - rolling_total), 2)

    if float(amount) > face_only_max:
        required = "face+mpin"
        reason = "over_per_tx"
    elif rolling_total + float(amount) > face_only_cap:
        required = "face+mpin"
        reason = "over_rolling_cap"
    else:
        required = "face"
        reason = None

    return {
        "required": required,
        "reason": reason,
        "rolling_total": round(rolling_total, 2),
        "face_only_max": face_only_max,
        "face_only_cap": face_only_cap,
        "face_only_remaining": remaining,
    }


def required_approval(session: Session, username: str, amount: float) -> str:
    """
    Returns 'face' when amount <= FACE_ONLY_MAX_PER_TX and rolling_total + amount <= FACE_ONLY_ROLLING_CAP;
    otherwise returns 'face+mpin'.
    """
    return evaluate_approval(session, username, amount)["required"]


def log_payment_approval(
    *,
    username: str,
    amount: float,
    channel: str,
    required: str,
    method_used: str,
    identity_result: str,
    liveness_result: str,
    best_similarity: Optional[float],
    liveness_score: Optional[float],
    rolling_total: float,
    outcome: str,
    elapsed_ms: float,
) -> None:
    """Logs one sanitized server-side line per payment approval attempt (never logs secrets or vectors)."""
    _logger.info(
        "Payment approval user='%s' amount=%.2f channel=%s required=%s method=%s "
        "identity=%s liveness=%s best_similarity=%s liveness_score=%s rolling_total=%.2f "
        "outcome=%s elapsed_ms=%.1f",
        username,
        float(amount),
        channel,
        required,
        method_used,
        identity_result,
        liveness_result,
        f"{best_similarity:.4f}" if best_similarity is not None else "n/a",
        f"{liveness_score:.3f}" if liveness_score is not None else "n/a",
        float(rolling_total),
        outcome,
        float(elapsed_ms),
    )


def raise_face_locked_http(secs_remaining: int) -> None:
    mins_remaining = max(1, math.ceil(secs_remaining / 60))
    raise HTTPException(
        status_code=423,
        detail=f"Face login is temporarily locked. Try again in {mins_remaining} minutes.",
    )


async def verify_payment_face_frames(
    session: Session,
    user: UserTable,
    frames: list[str],
    *,
    amount: float,
    channel: str,
    required: str,
    method_used: str,
    rolling_total: float,
    start_time: float,
    pending_info: Optional[dict] = None,
):
    """
    Runs shared verify_face_frames for payment approvals and translates non-passing outcomes
    into the exact HTTP errors, face lockout accounting, per-pending 409 fallback, and audit log line.
    """
    username = user.username
    locked, secs_remaining = is_face_locked(user)
    if locked:
        log_payment_approval(
            username=username,
            amount=amount,
            channel=channel,
            required=required,
            method_used=method_used,
            identity_result="locked",
            liveness_result="skipped",
            best_similarity=None,
            liveness_score=None,
            rolling_total=rolling_total,
            outcome="face_locked",
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )
        raise_face_locked_http(secs_remaining)

    res = await face_verification.verify_face_frames(session, user, frames)

    def _log_fail(id_res: str, live_res: str, outcome: str) -> None:
        log_payment_approval(
            username=username,
            amount=amount,
            channel=channel,
            required=required,
            method_used=method_used,
            identity_result=id_res,
            liveness_result=live_res,
            best_similarity=res.best_similarity,
            liveness_score=res.liveness_score,
            rolling_total=rolling_total,
            outcome=outcome,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    if res.reason == "invalid_image":
        _log_fail("error", "error", "invalid_image")
        raise HTTPException(status_code=400, detail="Invalid image.")
    if res.reason == "too_dark":
        _log_fail("skipped", "skipped", "too_dark")
        raise HTTPException(status_code=400, detail="Image too dark. Please add light and try again.")
    if res.reason == "no_current_embedding":
        _log_fail("not_enrolled", "skipped", "no_current_embedding")
        raise PaymentFaceError(403, "Face not verified. Please enrol your face scan in Settings.", "face_not_verified")
    if res.reason in {"model_unavailable", "model_error"}:
        _log_fail("error", "error", res.reason)
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
    if res.reason == "face_too_small":
        _log_fail("skipped", "skipped", "face_too_small")
        raise HTTPException(status_code=400, detail="Please move closer to the camera.")

    if res.reason == "liveness_failed":
        id_str = "pass" if res.identity_passed else "fail"
        _log_fail(id_str, "fail", "liveness_failed")
        raise PaymentFaceError(403, "Face not verified. Please look directly at the camera.", "face_not_verified")

    if res.reason in {"no_face_detected", "identity_mismatch"} or not res.identity_passed:
        live_str = "pass" if res.liveness_passed else ("skipped" if res.reason == "no_face_detected" else "fail")
        new_failures = register_face_failure(session, username)
        pending_failures = None
        if pending_info is not None:
            pending_failures = get_state_store().increment_pending_face_failures(
                username,
                pending_info.get("pending_id"),
            )
            if pending_failures is None:
                pending_failures = int(pending_info.get("face_failures", 0)) + 1
            pending_info["face_failures"] = pending_failures
        _log_fail("fail", live_str, res.reason)

        if new_failures >= FACE_MAX_FAILURES:
            refreshed = session.exec(select(UserTable).where(UserTable.username == username)).first()
            _, lock_secs = is_face_locked(refreshed)
            raise_face_locked_http(lock_secs)

        if pending_info is not None and (pending_failures or 0) >= PENDING_FACE_MAX_FAILURES:
            raise HTTPException(status_code=409, detail="Please confirm with your MPIN instead.")

        if res.reason == "no_face_detected":
            raise PaymentFaceError(403, "No face detected. Please look directly at the camera.", "no_face")
        raise PaymentFaceError(403, "Face not recognised.", "face_not_recognised")

    return res
