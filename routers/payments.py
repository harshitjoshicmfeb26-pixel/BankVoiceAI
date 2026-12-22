import datetime
import math
import time
from fastapi import APIRouter, HTTPException, Depends, Request
from sqlmodel import Session, select

from audit import record_audit_event
import payment_auth
from database import get_db_session
from models import UserTable, TransactionTable
from money import paise_to_rupees_decimal, paise_to_rupees_str, to_paise
from rate_limit import (
    PAYMENT_APPROVAL_RATE_LIMIT_MAX,
    PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS,
    enforce_rate_limit,
)
from schemas import DirectPaymentRequest
from transfers import (
    MAX_IMPS_DAILY_LIMIT_PAISE,
    MAX_IMPS_PER_TX_PAISE,
    FaceApprovalNotAllowed,
    InsufficientFundsError,
    TransferError,
    execute_transfer,
)

router = APIRouter()

from utils import check_mpin_with_lockout, get_current_user, is_mpin_locked, reset_face_failures


def _classify_transfer_error(exc: TransferError) -> str:
    if isinstance(exc, InsufficientFundsError):
        return "insufficient_funds"
    if isinstance(exc, FaceApprovalNotAllowed):
        return "cap"
    if "cap" in str(exc).lower():
        return "cap"
    return "limit"


@router.get("/api/payments/approval-requirements")
async def get_payment_approval_requirements(
    amount: str,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user),
):
    try:
        amount_paise = to_paise(amount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    eval_info = payment_auth.evaluate_approval(session, current_user, amount_paise)
    return {
        "required": eval_info["required"],
        "reason": eval_info["reason"],
        "rolling_total": paise_to_rupees_decimal(eval_info["rolling_total_paise"]),
        "face_only_max": paise_to_rupees_decimal(eval_info["face_only_max_paise"]),
        "face_only_cap": paise_to_rupees_decimal(eval_info["face_only_cap_paise"]),
        "face_only_remaining": paise_to_rupees_decimal(eval_info["face_only_remaining_paise"]),
    }


@router.post("/api/payments/transfer")
async def direct_transfer_endpoint(
    request: DirectPaymentRequest, 
    http_request: Request,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    start_time = time.perf_counter()
    sender_username = request.username.lower().strip()
    if sender_username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You can only transfer money from your own authenticated account.")
    recipient_username = request.recipient_username.lower().strip()

    if request.frames is not None:
        enforce_rate_limit(
            bucket="payment_approval",
            username=sender_username,
            limit=PAYMENT_APPROVAL_RATE_LIMIT_MAX,
            window_seconds=PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS,
            endpoint="/api/payments/transfer",
            channel="web",
            request=http_request,
        )
    
    if sender_username == recipient_username:
        raise HTTPException(status_code=400, detail="Cannot transfer money to yourself.")

    try:
        amount_paise = to_paise(request.amount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Enforce IMPS limits from banking operations policy
    if amount_paise > MAX_IMPS_PER_TX_PAISE:
        record_audit_event(
            "quick_transfer",
            username=sender_username,
            channel="web",
            request=http_request,
            details={"status": "rejected", "reason": "limit", "amount_paise": amount_paise, "recipient": recipient_username, "channel": "web"},
        )
        raise HTTPException(
            status_code=400, 
            detail=f"Transfer amount exceeds maximum per-transaction limit of {paise_to_rupees_str(MAX_IMPS_PER_TX_PAISE)}."
        )

    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    recent_txs = session.exec(
        select(TransactionTable).where(
            TransactionTable.username == sender_username,
            TransactionTable.type.ilike("debit"),
            TransactionTable.date.like(f"{today_str}%")
        )
    ).all()
    daily_spent_paise = sum(int(t.amount_paise) for t in recent_txs)
    if daily_spent_paise + amount_paise > MAX_IMPS_DAILY_LIMIT_PAISE:
        remaining_paise = max(0, MAX_IMPS_DAILY_LIMIT_PAISE - daily_spent_paise)
        record_audit_event(
            "quick_transfer",
            username=sender_username,
            channel="web",
            request=http_request,
            details={"status": "rejected", "reason": "limit", "amount_paise": amount_paise, "recipient": recipient_username, "channel": "web"},
        )
        raise HTTPException(
            status_code=400,
            detail=f"Daily IMPS transfer limit of {paise_to_rupees_str(MAX_IMPS_DAILY_LIMIT_PAISE)} exceeded. You have already transferred {paise_to_rupees_str(daily_spent_paise)} today. Remaining daily allowance: {paise_to_rupees_str(remaining_paise)}."
        )
        
    sender = session.exec(select(UserTable).where(UserTable.username == sender_username)).first()
    if not sender:
        raise HTTPException(status_code=404, detail="Sender not found.")
        
    recipient = session.exec(select(UserTable).where(UserTable.username == recipient_username)).first()
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found.")
        
    def save_mpin_hash(hashed):
        sender.mpin = hashed
        session.add(sender)
        session.commit()

    rolling_total_paise = payment_auth.compute_face_only_rolling_total_paise(session, sender_username)
    required = payment_auth.required_approval(session, sender_username, amount_paise)

    identity_result = "n/a"
    liveness_result = "n/a"
    best_similarity = None
    liveness_score = None

    if request.frames is not None:
        method_used = required
        if required == "face+mpin":
            if not request.mpin or not request.mpin.strip():
                payment_auth.log_payment_approval(
                    username=sender_username,
                    amount_paise=amount_paise,
                    channel="web",
                    required=required,
                    method_used=method_used,
                    identity_result="skipped",
                    liveness_result="skipped",
                    best_similarity=None,
                    liveness_score=None,
                    rolling_total_paise=rolling_total_paise,
                    outcome="mpin_missing",
                    elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
                )
                record_audit_event(
                    "quick_transfer",
                    username=sender_username,
                    channel="web",
                    request=http_request,
                    details={"status": "rejected", "reason": "wrong_mpin", "method": method_used, "amount_paise": amount_paise, "recipient": recipient_username, "channel": "web"},
                )
                raise HTTPException(status_code=400, detail="MPIN required for this transfer.")
            locked_mpin, secs_mpin = is_mpin_locked(sender)
            if locked_mpin:
                mins_mpin = max(1, math.ceil(secs_mpin / 60))
                payment_auth.log_payment_approval(
                    username=sender_username,
                    amount_paise=amount_paise,
                    channel="web",
                    required=required,
                    method_used=method_used,
                    identity_result="skipped",
                    liveness_result="skipped",
                    best_similarity=None,
                    liveness_score=None,
                    rolling_total_paise=rolling_total_paise,
                    outcome="mpin_locked",
                    elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
                )
                record_audit_event(
                    "quick_transfer",
                    username=sender_username,
                    channel="web",
                    request=http_request,
                    details={"status": "rejected", "reason": "locked", "method": method_used, "amount_paise": amount_paise, "recipient": recipient_username, "channel": "web"},
                )
                raise HTTPException(
                    status_code=423,
                    detail=f"Transfers are temporarily locked. Try again in {mins_mpin} minutes.",
                )

        try:
            face_res = await payment_auth.verify_payment_face_frames(
                session,
                sender,
                request.frames,
                amount_paise=amount_paise,
                channel="web",
                required=required,
                method_used=method_used,
                rolling_total_paise=rolling_total_paise,
                start_time=start_time,
            )
        except payment_auth.PaymentFaceError as pfe:
            reason_map = {
                "face_not_verified": "liveness_failed",
                "face_not_recognised": "face_not_recognised",
                "no_face": "face_not_recognised",
            }
            record_audit_event(
                "quick_transfer",
                username=sender_username,
                channel="web",
                request=http_request,
                details={
                    "status": "rejected",
                    "reason": reason_map.get(pfe.code, "face_not_recognised"),
                    "method": method_used,
                    "amount_paise": amount_paise,
                    "recipient": recipient_username,
                    "channel": "web",
                },
            )
            raise
        except HTTPException as exc:
            record_audit_event(
                "quick_transfer",
                username=sender_username,
                channel="web",
                request=http_request,
                details={
                    "status": "rejected",
                    "reason": "locked" if exc.status_code == 423 else "face_not_recognised",
                    "method": method_used,
                    "amount_paise": amount_paise,
                    "recipient": recipient_username,
                    "channel": "web",
                },
            )
            raise

        identity_result = "pass" if face_res.identity_passed else "fail"
        liveness_result = "pass" if face_res.liveness_passed else "fail"
        best_similarity = face_res.best_similarity
        liveness_score = face_res.liveness_score
        reset_face_failures(session, sender_username)

        if required == "face+mpin":
            try:
                check_mpin_with_lockout(session, sender, request.mpin, on_success_callback=save_mpin_hash)
            except HTTPException as exc:
                payment_auth.log_payment_approval(
                    username=sender_username,
                    amount_paise=amount_paise,
                    channel="web",
                    required=required,
                    method_used=method_used,
                    identity_result=identity_result,
                    liveness_result=liveness_result,
                    best_similarity=best_similarity,
                    liveness_score=liveness_score,
                    rolling_total_paise=rolling_total_paise,
                    outcome="mpin_locked" if exc.status_code == 423 else "incorrect_mpin",
                    elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
                )
                record_audit_event(
                    "quick_transfer",
                    username=sender_username,
                    channel="web",
                    request=http_request,
                    details={
                        "status": "rejected",
                        "reason": "locked" if exc.status_code == 423 else "wrong_mpin",
                        "method": method_used,
                        "amount_paise": amount_paise,
                        "recipient": recipient_username,
                        "channel": "web",
                    },
                )
                raise

        auth_method = required
    else:
        method_used = "mpin"
        if not request.mpin or not request.mpin.strip():
            payment_auth.log_payment_approval(
                username=sender_username,
                amount_paise=amount_paise,
                channel="web",
                required=required,
                method_used=method_used,
                identity_result=identity_result,
                liveness_result=liveness_result,
                best_similarity=None,
                liveness_score=None,
                rolling_total_paise=rolling_total_paise,
                outcome="mpin_missing",
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            )
            record_audit_event(
                "quick_transfer",
                username=sender_username,
                channel="web",
                request=http_request,
                details={"status": "rejected", "reason": "wrong_mpin", "method": method_used, "amount_paise": amount_paise, "recipient": recipient_username, "channel": "web"},
            )
            raise HTTPException(status_code=400, detail="MPIN required for this transfer.")

        try:
            check_mpin_with_lockout(session, sender, request.mpin, on_success_callback=save_mpin_hash)
        except HTTPException as exc:
            payment_auth.log_payment_approval(
                username=sender_username,
                amount_paise=amount_paise,
                channel="web",
                required=required,
                method_used=method_used,
                identity_result=identity_result,
                liveness_result=liveness_result,
                best_similarity=None,
                liveness_score=None,
                rolling_total_paise=rolling_total_paise,
                outcome="mpin_locked" if exc.status_code == 423 else "incorrect_mpin",
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            )
            record_audit_event(
                "quick_transfer",
                username=sender_username,
                channel="web",
                request=http_request,
                details={
                    "status": "rejected",
                    "reason": "locked" if exc.status_code == 423 else "wrong_mpin",
                    "method": method_used,
                    "amount_paise": amount_paise,
                    "recipient": recipient_username,
                    "channel": "web",
                },
            )
            raise
        auth_method = "mpin"

    try:
        result = execute_transfer(
            session=session,
            sender_username=sender_username,
            recipient_username=recipient_username,
            amount_paise=amount_paise,
            source_account=request.source_account,
            channel="web",
            auth_method=auth_method,
        )
    except TransferError as e:
        payment_auth.log_payment_approval(
            username=sender_username,
            amount_paise=amount_paise,
            channel="web",
            required=required,
            method_used=method_used,
            identity_result=identity_result,
            liveness_result=liveness_result,
            best_similarity=best_similarity,
            liveness_score=liveness_score,
            rolling_total_paise=rolling_total_paise,
            outcome="transfer_error",
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )
        record_audit_event(
            "quick_transfer",
            username=sender_username,
            channel="web",
            request=http_request,
            details={
                "status": "rejected",
                "reason": _classify_transfer_error(e),
                "method": auth_method,
                "amount_paise": amount_paise,
                "recipient": recipient_username,
                "channel": "web",
            },
        )
        raise HTTPException(status_code=400, detail=str(e))

    payment_auth.log_payment_approval(
        username=sender_username,
        amount_paise=amount_paise,
        channel="web",
        required=required,
        method_used=method_used,
        identity_result=identity_result,
        liveness_result=liveness_result,
        best_similarity=best_similarity,
        liveness_score=liveness_score,
        rolling_total_paise=rolling_total_paise,
        outcome="approved",
        elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
    )
    record_audit_event(
        "quick_transfer",
        username=sender_username,
        channel="web",
        request=http_request,
        details={
            "status": "approved",
            "method": auth_method,
            "amount_paise": amount_paise,
            "recipient": recipient_username,
            "channel": "web",
            "tx_id": result.get("tx_id"),
        },
    )

    return {
        "success": True,
        "message": f"Successfully transferred {paise_to_rupees_str(amount_paise, grouping=False)} to {result['recipient_name']}."
    }
