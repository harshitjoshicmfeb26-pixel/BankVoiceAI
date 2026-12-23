import datetime
import logging
import math
import re
import os
import base64
import secrets
import time
from decimal import Decimal
from typing import Optional
import httpx
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.concurrency import run_in_threadpool
from google.genai import errors as genai_errors
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError, GoogleGenerativeAIError
from langgraph.errors import GraphRecursionError
from sqlmodel import Session, select
from langchain_core.messages import HumanMessage, AIMessage

from audit import record_audit_event
import fast_path
import payment_auth
from database import get_db_session
from models import UserTable, TransactionTable, FixedDepositTable
from money import paise_to_rupees_decimal, paise_to_rupees_str, to_paise
from rate_limit import (
    PAYMENT_APPROVAL_RATE_LIMIT_MAX,
    PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS,
    enforce_rate_limit,
)
from transfers import FaceApprovalNotAllowed, InsufficientFundsError, TransferError, execute_transfer
from assistant import (
    client,
    current_user_var,
    current_user_message_var,
    pending_clarification_var,
    current_language_var,
    last_queried_transactions,
    queried_transactions_box_var,
    last_rag_result_box_var,
)
from state_store import get_state_store
from agents_graph import agents_graph, last_llm_calls_var
from utils import (
    MPIN_MAX_FAILURES,
    _DEVANAGARI_DIGITS,
    transliterate_devanagari,
    normalize_spoken_digits,
    extract_message_amounts_and_corrections,
    ground_transfer_amount,
    get_user_current_state,
    get_current_user,
    verify_credential,
    is_mpin_locked,
    check_mpin_with_lockout,
    register_mpin_failure,
    reset_mpin_failures,
    reset_face_failures,
)
from translations import (
    get_translated_message,
    get_simulation_message
)
from schemas import CancelPendingTransferRequest, ChatRequest, FacePaymentApproveRequest

router = APIRouter()
_llm_logger = logging.getLogger("bankvoiceai.llm")

_ENGLISH_CANCEL_RE = re.compile(r"\b(?:cancel|abort|stop|no|nope)\b")
_NEW_TRANSFER_INTENT_RE = re.compile(
    r"(?:\b(?:send|transfer|pay|bhejo|rupees?|rupaye|rs\.?|inr)\b|₹|भेज|हस्तांतरण|पाठव|पैसे)",
    re.IGNORECASE,
)
_DEVANAGARI_CANCEL_WORDS = {"रद्द", "नहीं", "मत", "नको", "नाही"}
_ENGLISH_PIN_KEYWORD_RE = re.compile(r"\b(?:pin|mpin|password|otp)\b")
_DEVANAGARI_PIN_KEYWORDS = {"पिन", "पासवर्ड"}
_PIN_DIGITS_RE = re.compile(r"(?<!\d)\d{4,6}(?!\d)")
_TOKEN_EXTRACT_RE = re.compile(r"[^\s!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~।॥‘’“”]+")
_TRANSFER_SUCCESS_KEY_BY_AUTH_METHOD = {
    "face": "transfer_success_face",
    "face+mpin": "transfer_success_face_mpin",
    "mpin": "transfer_success",
}


def _build_transfer_success_message(
    auth_method: str,
    lang: str,
    *,
    amount_paise: int,
    recipient_name: str,
    source: str,
    new_balance_paise: int,
) -> str:
    msg_key = _TRANSFER_SUCCESS_KEY_BY_AUTH_METHOD.get(auth_method)
    if not msg_key:
        raise ValueError(f"Unsupported transfer auth_method: {auth_method!r}")
    return get_translated_message(
        msg_key,
        lang,
        amount=paise_to_rupees_str(amount_paise, symbol="", grouping=False),
        recipient_name=recipient_name,
        source=source,
        new_balance=paise_to_rupees_str(new_balance_paise, symbol="", grouping=False),
    )


def _contains_sensitive_pin(message: str) -> bool:
    if not message:
        return False
    lowered = message.translate(_DEVANAGARI_DIGITS).lower()
    if not _PIN_DIGITS_RE.search(lowered):
        return False
    if _ENGLISH_PIN_KEYWORD_RE.search(lowered):
        return True
    tokens = set(_TOKEN_EXTRACT_RE.findall(lowered))
    return bool(tokens.intersection(_DEVANAGARI_PIN_KEYWORDS))
_API_FALLBACK_EXCEPTIONS = (
    GoogleGenerativeAIError,
    ChatGoogleGenerativeAIError,
    genai_errors.APIError,
    httpx.HTTPError,
    httpx.TimeoutException,
    TimeoutError,
)


def _is_cancel_intent(normalized_msg: str) -> bool:
    if _ENGLISH_CANCEL_RE.search(normalized_msg):
        return True
    tokens = set(_TOKEN_EXTRACT_RE.findall(normalized_msg))
    return bool(tokens.intersection(_DEVANAGARI_CANCEL_WORDS))


def _looks_like_new_transfer_intent(message: str) -> bool:
    return bool(_NEW_TRANSFER_INTENT_RE.search(message or ""))


def _record_superseded_pending(username: str, old_pending: dict, http_request: Request) -> None:
    record_audit_event(
        "transfer_cancelled",
        username=username,
        channel="voice",
        request=http_request,
        details={
            "reason": "superseded",
            "pending_id": old_pending.get("pending_id"),
            "amount_paise": old_pending.get("amount_paise"),
            "recipient": old_pending.get("recipient_username"),
        },
    )


def _record_clarification_requested(
    username: str,
    raw_message: str,
    found_numbers: list[Decimal],
    proposed_amount: Optional[Decimal],
    reason: Optional[str],
    http_request: Request,
) -> None:
    safe_msg = "[message withheld: contained a PIN]" if _contains_sensitive_pin(raw_message) else raw_message
    record_audit_event(
        "transfer_clarification_requested",
        username=username,
        channel="voice",
        request=http_request,
        details={
            "message": safe_msg,
            "numbers": [format(n, "f") if isinstance(n, Decimal) else str(n) for n in found_numbers],
            "proposed_amount": (
                (format(proposed_amount, "f") if isinstance(proposed_amount, Decimal) else str(proposed_amount))
                if proposed_amount is not None
                else None
            ),
            "reason": reason,
        },
    )

def _build_recipient_resolution_prompt(possible: list[dict], effective_language: str) -> str:
    options_str = " or ".join([f"{pr['name']} ({pr['username']})" for pr in possible])
    lang_lower = (effective_language or "").lower()
    if "hi" in lang_lower:
        return f"कृपया स्पष्ट करें कि आप किसे पैसे भेजना चाहते हैं: {options_str}?"
    if "mr" in lang_lower:
        return f"कृपया स्पष्ट करा की तुम्हाला कोणाला पैसे पाठवायचे आहेत: {options_str}?"
    return f"I found multiple matches. Did you mean {options_str}? Please specify the recipient's name or username."


def _fmt_inr_paise(paise_val: int) -> str:
    return paise_to_rupees_str(int(paise_val), symbol="", grouping=True, strip_whole_decimals=True)


def _build_new_pending_transfer_message(transfer_info: dict, effective_language: str) -> str:
    if transfer_info.get("pending_recipient_resolution"):
        return _build_recipient_resolution_prompt(
            transfer_info.get("possible_recipients", []),
            effective_language,
        )
    amount_paise = int(transfer_info["amount_paise"])
    amount_str = _fmt_inr_paise(amount_paise)
    recipient_name = transfer_info["recipient_name"]
    required = transfer_info.get("required", "face")
    if required == "face+mpin":
        base_msg = get_translated_message(
            "pending_transfer_face_mpin_prompt",
            effective_language,
            amount=amount_str,
            recipient_name=recipient_name,
        )
        reason = transfer_info.get("reason")
        if reason == "over_per_tx":
            reason_msg = get_translated_message(
                "reason_over_per_tx",
                effective_language,
                face_only_max=_fmt_inr_paise(int(transfer_info.get("face_only_max_paise", payment_auth.FACE_ONLY_MAX_PER_TX_PAISE))),
            )
            return f"{base_msg} {reason_msg}"
        if reason == "over_rolling_cap":
            reason_msg = get_translated_message(
                "reason_over_rolling_cap",
                effective_language,
                rolling_total=_fmt_inr_paise(int(transfer_info.get("rolling_total_paise", 0))),
                face_only_cap=_fmt_inr_paise(int(transfer_info.get("face_only_cap_paise", payment_auth.FACE_ONLY_ROLLING_CAP_PAISE))),
            )
            return f"{base_msg} {reason_msg}"
        return base_msg
    return get_translated_message(
        "pending_transfer_face_prompt",
        effective_language,
        amount=amount_str,
        recipient_name=recipient_name,
    )


def prune_chat_history(messages, max_messages=20):
    if len(messages) <= max_messages:
        return messages
    cutoff = len(messages) - max_messages
    for i in range(cutoff, len(messages)):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages[cutoff:]

def add_to_history(username: str, user_message: str, assistant_response: str):
    get_state_store().append_chat_messages(
        username,
        HumanMessage(content=user_message),
        AIMessage(content=assistant_response),
    )


_SPEECH_MONEY_RE = re.compile(
    r"(?:₹\s*[\d,]+|(?:^|[\s:(])[-+]?\s*(?:rs\.?|inr)\s*[\d,]+|[\d,]+(?:\.\d+)?\s*(?:rupees?|rupaye|inr|रुपये|रुपए)\b)",
    re.IGNORECASE,
)
_SPEECH_BALANCE_OR_PRINCIPAL_RE = re.compile(
    r"(?:\b(?:savings\s+account|checking\s+account|current\s+account|balance|balances|principal)\b|बैलेंस|शिल्लक|शेष\s+राशि|मुद्दल|मूलधन)",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$", re.MULTILINE)
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)


def build_speech_text(
    response_text: str,
    effective_language: str,
    *,
    queried_transactions=None,
) -> str:
    """
    Build spoken output for /api/chat (Private Voice Mode):
    never speak money amounts, balances, transaction tables, or FD principals aloud;
    return a short screen cue instead, otherwise return the plain text without markdown tables.
    """
    text = response_text or ""
    normalized = text.translate(_DEVANAGARI_DIGITS)

    has_tx_rows = isinstance(queried_transactions, list) and len(queried_transactions) > 0
    has_md_table = bool(_MD_TABLE_SEP_RE.search(text))
    has_money = bool(_SPEECH_MONEY_RE.search(normalized))
    has_balance_num = bool(_SPEECH_BALANCE_OR_PRINCIPAL_RE.search(normalized) and re.search(r"\d", normalized))

    if has_tx_rows or has_md_table or has_money or has_balance_num:
        return get_translated_message("speech_details_cue", effective_language)

    plain = _MD_TABLE_ROW_RE.sub("", text)
    plain = re.sub(r"[`*_#]+", "", plain)
    return " ".join(plain.split())


def _with_speech_text(resp: dict, effective_language: str) -> dict:
    resp["speech_text"] = build_speech_text(
        resp.get("response", ""),
        effective_language,
        queried_transactions=resp.get("queried_transactions"),
    )
    return resp


def _attach_pending_metadata(resp: dict, username: str, session: Session, effective_language: str) -> dict:
    if not resp.get("pending_transfer"):
        return _with_speech_text(resp, effective_language)
    store = get_state_store()
    tx_info = store.get_pending_transfer(username)
    if not tx_info:
        return _with_speech_text(resp, effective_language)
    changed = False
    if "pending_id" not in tx_info:
        tx_info["pending_id"] = secrets.token_urlsafe(16)
        changed = True
    if "created_at" not in tx_info:
        tx_info["created_at"] = time.time()
        changed = True
    if "required" not in tx_info or "rolling_total_paise" not in tx_info:
        approval_info = payment_auth.evaluate_approval(session, username, int(tx_info["amount_paise"]))
        tx_info["required"] = approval_info["required"]
        tx_info["reason"] = approval_info["reason"]
        tx_info["rolling_total_paise"] = approval_info["rolling_total_paise"]
        tx_info["face_only_max_paise"] = approval_info["face_only_max_paise"]
        tx_info["face_only_cap_paise"] = approval_info["face_only_cap_paise"]
        changed = True
    if "face_failures" not in tx_info:
        tx_info["face_failures"] = 0
        changed = True
    if "language" not in tx_info:
        tx_info["language"] = effective_language
        changed = True
    if changed:
        store.set_pending_transfer(username, tx_info, preserve_ttl=True)
    resp["pending_id"] = tx_info["pending_id"]
    resp["required_approval"] = tx_info["required"]
    resp["reason"] = tx_info.get("reason")
    resp["rolling_total"] = paise_to_rupees_decimal(int(tx_info.get("rolling_total_paise", 0)))
    resp["face_only_max"] = paise_to_rupees_decimal(
        int(tx_info.get("face_only_max_paise", payment_auth.FACE_ONLY_MAX_PER_TX_PAISE))
    )
    resp["face_only_cap"] = paise_to_rupees_decimal(
        int(tx_info.get("face_only_cap_paise", payment_auth.FACE_ONLY_ROLLING_CAP_PAISE))
    )
    return _with_speech_text(resp, effective_language)


def _is_pending_expired(tx_info: dict) -> bool:
    created_at = tx_info.get("created_at")
    if created_at is None:
        return False
    return (time.time() - float(created_at)) > payment_auth.PENDING_TRANSFER_TTL_SECONDS


def _classify_transfer_error(exc: TransferError) -> str:
    if isinstance(exc, InsufficientFundsError):
        return "insufficient_funds"
    if isinstance(exc, FaceApprovalNotAllowed):
        return "cap"
    if "cap" in str(exc).lower():
        return "cap"
    return "limit"


def _audit_transfer_requested(
    username: str,
    raw_message: str,
    tx_info: dict,
    http_request: Request,
) -> None:
    safe_message = "[message withheld: contained a PIN]" if _contains_sensitive_pin(raw_message) else raw_message
    record_audit_event(
        "transfer_requested",
        username=username,
        channel="voice",
        request=http_request,
        details={
            "message": safe_message,
            "amount_paise": tx_info.get("amount_paise"),
            "recipient": tx_info.get("recipient_username"),
            "required": tx_info.get("required"),
            "reason": tx_info.get("reason"),
            "pending_id": tx_info.get("pending_id"),
        },
    )


def _invoke_graph_sync(
    inputs: dict,
    *,
    username: str,
    effective_language: str,
    raw_message: str,
    clarification_box: dict,
    llm_calls: list[dict],
) -> tuple[dict, Optional[list]]:
    tx_box: dict = {}
    rag_box: dict = {}
    tok_user = current_user_var.set(username)
    tok_lang = current_language_var.set(effective_language)
    tok_msg = current_user_message_var.set(raw_message)
    tok_clar = pending_clarification_var.set(clarification_box)
    tok_calls = last_llm_calls_var.set(llm_calls)
    tok_txs = last_queried_transactions.set(None)
    tok_tx_box = queried_transactions_box_var.set(tx_box)
    tok_rag = last_rag_result_box_var.set(rag_box)
    try:
        result = agents_graph.invoke(inputs, config={"recursion_limit": 12})
        queried_txs = tx_box["rows"] if "rows" in tx_box else last_queried_transactions.get()
        return result, queried_txs
    finally:
        last_rag_result_box_var.reset(tok_rag)
        queried_transactions_box_var.reset(tok_tx_box)
        last_queried_transactions.reset(tok_txs)
        last_llm_calls_var.reset(tok_calls)
        pending_clarification_var.reset(tok_clar)
        current_user_message_var.reset(tok_msg)
        current_language_var.reset(tok_lang)
        current_user_var.reset(tok_user)


@router.post("/api/chat")
async def chat_endpoint(
    request: ChatRequest, 
    http_request: Request,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    username = request.username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You cannot chat on behalf of another user.")
    db_user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="User session not found.")
        
    current_user_var.set(username)
    from rag_service import detect_query_language
    effective_language = detect_query_language(request.message, request.language)
    current_language_var.set(effective_language)

    # Check if there is a pending transfer for this user
    store = get_state_store()
    transfer_info = store.get_pending_transfer(username)
    if transfer_info is not None:
        user_msg = request.message.lower().strip()
        user_msg = normalize_spoken_digits(user_msg)

        resp = None
        pin_attempt = False
        is_new_transfer_msg = _looks_like_new_transfer_intent(request.message)
        mpin_match = None if is_new_transfer_msg else re.search(r"\b(\d{4})\b", user_msg)

        if _is_pending_expired(transfer_info):
            expired_pin = bool(mpin_match and not transfer_info.get("pending_recipient_resolution"))
            store.delete_pending_transfer(username)
            record_audit_event(
                "transfer_expired",
                username=username,
                channel="voice",
                request=http_request,
                details={
                    "pending_id": transfer_info.get("pending_id"),
                    "amount_paise": transfer_info.get("amount_paise"),
                    "recipient": transfer_info.get("recipient_username"),
                },
            )
            expired_text = get_translated_message("transfer_expired", effective_language)
            stored_user_message = "[MPIN entered]" if expired_pin else request.message
            add_to_history(username, stored_user_message, expired_text)
            return _with_speech_text(
                {
                    "response": expired_text,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": False,
                    "language": effective_language,
                },
                effective_language,
            )

        # Check for a 4-digit MPIN BEFORE cancel words when awaiting MPIN confirmation
        if mpin_match and not transfer_info.get("pending_recipient_resolution"):
            pin_attempt = True
            entered_mpin = mpin_match.group(1)
            tx_amount_paise = int(transfer_info["amount_paise"])
            tx_required = transfer_info.get("required") or payment_auth.required_approval(session, username, tx_amount_paise)
            rolling_total_paise = payment_auth.compute_face_only_rolling_total_paise(session, username)
            attempt_start = time.perf_counter()

            locked, secs_remaining = is_mpin_locked(db_user)
            if locked:
                store.delete_pending_transfer(username)
                mins_remaining = max(1, math.ceil(secs_remaining / 60))
                payment_auth.log_payment_approval(
                    username=username,
                    amount_paise=tx_amount_paise,
                    channel="voice",
                    required=tx_required,
                    method_used="mpin",
                    identity_result="n/a",
                    liveness_result="n/a",
                    best_similarity=None,
                    liveness_score=None,
                    rolling_total_paise=rolling_total_paise,
                    outcome="mpin_locked",
                    elapsed_ms=(time.perf_counter() - attempt_start) * 1000.0,
                )
                record_audit_event(
                    "transfer_rejected",
                    username=username,
                    channel="voice",
                    request=http_request,
                    details={
                        "reason": "locked",
                        "amount_paise": tx_amount_paise,
                        "recipient": transfer_info.get("recipient_username"),
                        "channel": "voice",
                    },
                )
                resp = {
                    "response": get_translated_message("mpin_locked", effective_language, minutes=mins_remaining),
                    "state": get_user_current_state(username, session),
                    "pending_transfer": False,
                    "language": effective_language
                }
            else:
                # Verify MPIN
                def save_mpin_hash(hashed):
                    db_user.mpin = hashed
                    session.add(db_user)
                    session.commit()

                if verify_credential(
                    entered_mpin,
                    db_user.mpin,
                    kind="mpin",
                    on_success_callback=save_mpin_hash,
                ):
                    # MPIN is correct! Reset failure counter and atomically claim before moving money.
                    reset_mpin_failures(session, username)
                    tx_info = store.claim_pending_transfer(username, transfer_info.get("pending_id"))
                    if tx_info is None:
                        resp = {
                            "response": get_translated_message("transfer_expired", effective_language),
                            "state": get_user_current_state(username, session),
                            "pending_transfer": False,
                            "language": effective_language,
                        }
                    else:
                        recipient_uname = tx_info["recipient_username"]
                        recipient_name = tx_info["recipient_name"]
                        amount_paise = int(tx_info["amount_paise"])
                        source = tx_info["source_account"]

                        chat_auth_method = "mpin"
                        try:
                            result = execute_transfer(
                                session=session,
                                sender_username=username,
                                recipient_username=recipient_uname,
                                amount_paise=amount_paise,
                                source_account=source,
                                channel="voice",
                                auth_method=chat_auth_method,
                            )
                            response_text = _build_transfer_success_message(
                                chat_auth_method,
                                effective_language,
                                amount_paise=amount_paise,
                                recipient_name=result["recipient_name"],
                                source=source,
                                new_balance_paise=result["new_balance_paise"],
                            )
                            payment_auth.log_payment_approval(
                                username=username,
                                amount_paise=amount_paise,
                                channel="voice",
                                required=tx_required,
                                method_used=chat_auth_method,
                                identity_result="n/a",
                                liveness_result="n/a",
                                best_similarity=None,
                                liveness_score=None,
                                rolling_total_paise=rolling_total_paise,
                                outcome="approved",
                                elapsed_ms=(time.perf_counter() - attempt_start) * 1000.0,
                            )
                            record_audit_event(
                                "transfer_approved",
                                username=username,
                                channel="voice",
                                request=http_request,
                                details={
                                    "method": chat_auth_method,
                                    "amount_paise": amount_paise,
                                    "recipient": recipient_uname,
                                    "channel": "voice",
                                    "tx_id": result.get("tx_id"),
                                },
                            )
                        except TransferError as e:
                            payment_auth.log_payment_approval(
                                username=username,
                                amount_paise=tx_amount_paise,
                                channel="voice",
                                required=tx_required,
                                method_used="mpin",
                                identity_result="n/a",
                                liveness_result="n/a",
                                best_similarity=None,
                                liveness_score=None,
                                rolling_total_paise=rolling_total_paise,
                                outcome="transfer_error",
                                elapsed_ms=(time.perf_counter() - attempt_start) * 1000.0,
                            )
                            record_audit_event(
                                "transfer_rejected",
                                username=username,
                                channel="voice",
                                request=http_request,
                                details={
                                    "reason": _classify_transfer_error(e),
                                    "amount_paise": amount_paise,
                                    "recipient": recipient_uname,
                                    "channel": "voice",
                                },
                            )
                            response_text = get_translated_message("transfer_failed", effective_language, error=str(e))
                        except Exception:
                            logging.exception("Unexpected error during voice transfer execution for user '%s'", username)
                            payment_auth.log_payment_approval(
                                username=username,
                                amount_paise=tx_amount_paise,
                                channel="voice",
                                required=tx_required,
                                method_used="mpin",
                                identity_result="n/a",
                                liveness_result="n/a",
                                best_similarity=None,
                                liveness_score=None,
                                rolling_total_paise=rolling_total_paise,
                                outcome="error",
                                elapsed_ms=(time.perf_counter() - attempt_start) * 1000.0,
                            )
                            response_text = get_translated_message(
                                "transfer_failed",
                                effective_language,
                                error="an internal error occurred",
                            )

                        resp = {
                            "response": response_text,
                            "state": get_user_current_state(username, session),
                            "pending_transfer": False,
                            "language": effective_language
                        }
                else:
                    # Incorrect MPIN
                    new_failures = register_mpin_failure(session, username)
                    tx_info = transfer_info
                    attempts = tx_info.get("attempts", 0) + 1
                    tx_info["attempts"] = attempts
                    payment_auth.log_payment_approval(
                        username=username,
                        amount_paise=tx_amount_paise,
                        channel="voice",
                        required=tx_required,
                        method_used="mpin",
                        identity_result="n/a",
                        liveness_result="n/a",
                        best_similarity=None,
                        liveness_score=None,
                        rolling_total_paise=rolling_total_paise,
                        outcome="mpin_locked" if new_failures >= MPIN_MAX_FAILURES else "incorrect_mpin",
                        elapsed_ms=(time.perf_counter() - attempt_start) * 1000.0,
                    )
                    record_audit_event(
                        "transfer_rejected",
                        username=username,
                        channel="voice",
                        request=http_request,
                        details={
                            "reason": "locked" if new_failures >= MPIN_MAX_FAILURES else "wrong_mpin",
                            "amount_paise": tx_amount_paise,
                            "recipient": transfer_info.get("recipient_username"),
                            "channel": "voice",
                        },
                    )

                    if new_failures >= MPIN_MAX_FAILURES:
                        store.delete_pending_transfer(username)
                        db_user = session.exec(select(UserTable).where(UserTable.username == username)).first()
                        _, secs_remaining = is_mpin_locked(db_user)
                        mins_remaining = max(1, math.ceil(secs_remaining / 60))
                        resp = {
                            "response": get_translated_message("mpin_locked", effective_language, minutes=mins_remaining),
                            "state": get_user_current_state(username, session),
                            "pending_transfer": False,
                            "language": effective_language
                        }
                    elif attempts >= 3:
                        # Cancel the transfer and signal logout
                        store.delete_pending_transfer(username)
                        resp = {
                            "response": get_translated_message("too_many_attempts", effective_language),
                            "state": get_user_current_state(username, session),
                            "pending_transfer": False,
                            "logout": True,
                            "language": effective_language
                        }
                    else:
                        store.set_pending_transfer(username, tx_info, preserve_ttl=True)
                        remaining_attempts = 3 - attempts
                        attempt_word = "attempt" if remaining_attempts == 1 else "attempts"
                        if "hi" in (effective_language or "").lower():
                            attempt_word = "प्रयास"
                        elif "mr" in (effective_language or "").lower():
                            attempt_word = "प्रयत्न"

                        resp = {
                            "response": get_translated_message("incorrect_mpin", effective_language, remaining_attempts=remaining_attempts, attempt_word=attempt_word),
                            "state": get_user_current_state(username, session),
                            "pending_transfer": True,
                            "language": effective_language
                        }
        elif not mpin_match and _is_cancel_intent(user_msg):
            store.claim_pending_transfer(username, transfer_info.get("pending_id"))
            record_audit_event(
                "transfer_cancelled",
                username=username,
                channel="voice",
                request=http_request,
                details={
                    "pending_id": transfer_info.get("pending_id"),
                    "amount_paise": transfer_info.get("amount_paise"),
                    "recipient": transfer_info.get("recipient_username"),
                },
            )
            resp = {
                "response": get_translated_message("cancel_success", effective_language),
                "state": get_user_current_state(username, session),
                "pending_transfer": False,
                "language": effective_language
            }
        elif transfer_info.get("pending_recipient_resolution"):
            possible = transfer_info["possible_recipients"]
            matched_recipient = None
            msg_clean = transliterate_devanagari(user_msg)

            # 1. Exact full name match
            for pr in possible:
                p_name_lower = pr["name"].lower()
                p_name_trans = transliterate_devanagari(p_name_lower)
                if msg_clean == p_name_lower or msg_clean == p_name_trans:
                    matched_recipient = pr
                    break

            # 2. Exact username match
            if not matched_recipient:
                for pr in possible:
                    if msg_clean == pr["username"].lower():
                        matched_recipient = pr
                        break

            # 3. Substring full name match
            if not matched_recipient:
                for pr in possible:
                    p_name_trans = transliterate_devanagari(pr["name"].lower())
                    if p_name_trans in msg_clean:
                        matched_recipient = pr
                        break

            # 4. Whole-word username match
            if not matched_recipient:
                for pr in possible:
                    p_uname = pr["username"].lower()
                    if re.search(rf"\b{re.escape(p_uname)}\b", msg_clean):
                        matched_recipient = pr
                        break

            # 5. First name match
            if not matched_recipient:
                for pr in possible:
                    first_name = pr["name"].split()[0].lower()
                    first_name_trans = transliterate_devanagari(first_name)
                    if first_name_trans in msg_clean:
                        matched_recipient = pr
                        break

            if matched_recipient:
                transfer_info["recipient_username"] = matched_recipient["username"]
                transfer_info["recipient_name"] = matched_recipient["name"]
                del transfer_info["pending_recipient_resolution"]
                del transfer_info["possible_recipients"]
                store.set_pending_transfer(username, transfer_info, preserve_ttl=True)
                _audit_transfer_requested(username, request.message, transfer_info, http_request)

                response_text = _build_new_pending_transfer_message(transfer_info, effective_language)
                resp = {
                    "response": response_text,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": True,
                    "language": effective_language
                }
            else:
                prompt_msg = _build_recipient_resolution_prompt(possible, effective_language)

                resp = {
                    "response": prompt_msg,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": True,
                    "language": effective_language
                }
        elif _looks_like_new_transfer_intent(request.message):
            # User issued a fresh transfer request while one was already pending;
            # fall through to the new-request handler which will supersede or clarify.
            resp = None
        else:
            # User sent a message but did not provide a 4-digit MPIN or cancel
            transfer_details = transfer_info
            resp = {
                "response": _build_new_pending_transfer_message(transfer_details, effective_language),
                "state": get_user_current_state(username, session),
                "pending_transfer": True,
                "language": effective_language
            }
        if resp:
            _attach_pending_metadata(resp, username, session, effective_language)
            stored_user_message = "[MPIN entered]" if pin_attempt else request.message
            add_to_history(username, stored_user_message, resp["response"])
            return resp

    # Layer 3: guard against users sharing PIN/password/OTP with a 4-6 digit number in normal chat
    if _contains_sensitive_pin(request.message):
        reply_text = get_translated_message("never_share_pin", effective_language)
        add_to_history(username, "[message withheld: contained a PIN]", reply_text)
        return _with_speech_text(
            {
                "response": reply_text,
                "state": get_user_current_state(username, session),
                "pending_transfer": False,
                "queried_transactions": None,
                "active_agent": None,
                "language": effective_language,
            },
            effective_language,
        )

    chat_start_t0 = time.perf_counter()
    old_pending = store.get_pending_transfer(username)

    fp_result = fast_path.try_handle_fast_path(session, username, request.message, effective_language)
    if fp_result is not None:
        pending_after = store.get_pending_transfer(username)
        if fp_result["kind"] == "pending":
            if old_pending is not None and pending_after and pending_after.get("pending_id") != old_pending.get("pending_id"):
                _record_superseded_pending(username, old_pending, http_request)
            response_text = _build_new_pending_transfer_message(pending_after, effective_language)
            _audit_transfer_requested(username, request.message, pending_after, http_request)
            has_pending = pending_after is not None
        else:
            response_text = fp_result["response_text"]
            has_pending = store.has_pending_transfer(username)

        total_ms = (time.perf_counter() - chat_start_t0) * 1000.0
        _llm_logger.info(
            "Chat /api/chat completed user=%s agent=%s models=[fast_path] total_latency_ms=%.1f",
            username,
            fp_result["active_agent"],
            total_ms,
        )
        resp = _attach_pending_metadata(
            {
                "response": response_text,
                "state": get_user_current_state(username, session),
                "pending_transfer": has_pending,
                "queried_transactions": fp_result.get("queried_transactions"),
                "active_agent": fp_result["active_agent"],
                "language": effective_language,
            },
            username,
            session,
            effective_language,
        )
        add_to_history(username, request.message, resp["response"])
        return resp

    current_user_message_var.set(request.message)
    clarification_box: dict = {}
    pending_clarification_var.set(clarification_box)
    llm_calls: list[dict] = []
    last_llm_calls_var.set(llm_calls)

    fallback_to_simulation = False
    api_error_msg = ""

    if client:
        try:
            lang_names = {
                "en-in": "English", "en-us": "English",
                "hi-in": "Hindi",
                "mr-in": "Marathi"
            }
            lang_name = lang_names.get((effective_language or "en-in").lower(), "English")

            # Build pruned message list without mutating stored chat history until the graph succeeds
            existing_history = store.get_chat_history(username)
            existing_history.append(HumanMessage(content=request.message))
            history_for_graph = prune_chat_history(existing_history)

            # Invoke LangGraph multi-agent system in threadpool (non-blocking) with recursion guard
            inputs = {
                "messages": history_for_graph,
                "db_user_name": db_user.name,
                "language_name": lang_name
            }
            result, queried_txs = await run_in_threadpool(
                _invoke_graph_sync,
                inputs,
                username=username,
                effective_language=effective_language,
                raw_message=request.message,
                clarification_box=clarification_box,
                llm_calls=llm_calls,
            )
            
            raw_content = result["messages"][-1].content
            if isinstance(raw_content, list):
                response_text = "".join([part if isinstance(part, str) else part.get("text", "") if isinstance(part, dict) else str(part) for part in raw_content])
            else:
                response_text = str(raw_content)
            active_agent = result["active_agent_name"]

            updated_messages = list(result["messages"])
            clarification = clarification_box if clarification_box else None
            pending_after = store.get_pending_transfer(username)

            if clarification is not None:
                if old_pending is not None:
                    store.delete_pending_transfer(username)
                    _record_superseded_pending(username, old_pending, http_request)
                response_text = get_translated_message("transfer_amount_clarification", effective_language)
                if updated_messages and isinstance(updated_messages[-1], AIMessage):
                    updated_messages[-1] = AIMessage(content=response_text)
                else:
                    updated_messages.append(AIMessage(content=response_text))
                _record_clarification_requested(
                    username=username,
                    raw_message=request.message,
                    found_numbers=clarification.get("numbers", []),
                    proposed_amount=clarification.get("proposed_amount"),
                    reason=clarification.get("reason"),
                    http_request=http_request,
                )
                pending_after = store.get_pending_transfer(username)
            elif pending_after is not None and (
                old_pending is None or pending_after.get("pending_id") != old_pending.get("pending_id")
            ):
                if old_pending is not None:
                    _record_superseded_pending(username, old_pending, http_request)
                # Never trust model text when a brand-new pending transfer was created
                response_text = _build_new_pending_transfer_message(pending_after, effective_language)
                _audit_transfer_requested(username, request.message, pending_after, http_request)
                if updated_messages and isinstance(updated_messages[-1], AIMessage):
                    updated_messages[-1] = AIMessage(content=response_text)
                else:
                    updated_messages.append(AIMessage(content=response_text))

            total_ms = (time.perf_counter() - chat_start_t0) * 1000.0
            answering_models = ", ".join(
                f"{c['node']}:{c['model']}({c['latency_ms']}ms)" for c in llm_calls
            ) or "none"
            _llm_logger.info(
                "Chat /api/chat completed user=%s agent=%s models=[%s] total_latency_ms=%.1f",
                username,
                active_agent,
                answering_models,
                total_ms,
            )
            current_user_message_var.set(None)
            pending_clarification_var.set(None)
            last_llm_calls_var.set(None)

            # Save the updated messages list back to state store
            store.replace_chat_history(username, updated_messages)

            # Expire session models to fetch updated balance state from DB tool adjustments
            session.expire_all()
            return _attach_pending_metadata(
                {
                    "response": response_text,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": pending_after is not None,
                    "queried_transactions": queried_txs,
                    "active_agent": active_agent,
                    "language": effective_language,
                },
                username,
                session,
                effective_language,
            )
        except GraphRecursionError:
            logging.warning("LangGraph recursion limit reached for user %s", username)
            polite_reply = "I couldn't complete that request, please rephrase."
            add_to_history(username, request.message, polite_reply)
            return _attach_pending_metadata(
                {
                    "response": polite_reply,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": store.has_pending_transfer(username),
                    "queried_transactions": None,
                    "active_agent": None,
                    "language": effective_language,
                },
                username,
                session,
                effective_language,
            )
        except _API_FALLBACK_EXCEPTIONS as e:
            fallback_to_simulation = True
            logging.warning("Gemini API failure, falling back cleanly without LLM: %s", e)
            api_error_msg = ""
        except Exception:
            logging.exception("Unexpected error during chat agent execution for user %s", username)
            return _attach_pending_metadata(
                {
                    "response": "Sorry, something went wrong while processing your request. Please try again later.",
                    "state": get_user_current_state(username, session),
                    "pending_transfer": store.has_pending_transfer(username),
                    "queried_transactions": None,
                    "active_agent": None,
                    "language": effective_language,
                },
                username,
                session,
                effective_language,
            )

    if not client or fallback_to_simulation:
        if not client and not fallback_to_simulation:
            logging.info("GEMINI_API_KEY is not configured; using offline simulation handler (configure GEMINI_API_KEY to enable Gemini LLM).")
        sim_agent = None
        sim_clarification = None
        user_msg = request.message.lower()
        response_text = ""
        
        if "send" in user_msg or "transfer" in user_msg or "भेज" in user_msg or "हस्तांतरण" in user_msg or "पाठव" in user_msg or "पैसे" in user_msg:
            found_amounts, correction_near = extract_message_amounts_and_corrections(request.message)
            unique_amounts: list[Decimal] = []
            for _amt in found_amounts:
                if _amt not in unique_amounts:
                    unique_amounts.append(_amt)

            amount_paise: Optional[int] = None
            invalid_amount_reason: Optional[str] = None
            if not correction_near and len(unique_amounts) == 1:
                try:
                    amount_paise = to_paise(unique_amounts[0], allow_zero=False)
                except ValueError:
                    invalid_amount_reason = "invalid_amount"

            if correction_near or len(unique_amounts) != 1 or amount_paise is None:
                clar_reason = (
                    "correction_near_number"
                    if correction_near
                    else (
                        invalid_amount_reason
                        or ("no_amount" if not unique_amounts else "multiple_amounts")
                    )
                )
                if old_pending is not None:
                    store.delete_pending_transfer(username)
                    _record_superseded_pending(username, old_pending, http_request)
                response_text = api_error_msg + get_translated_message("transfer_amount_clarification", effective_language)
                _record_clarification_requested(
                    username=username,
                    raw_message=request.message,
                    found_numbers=found_amounts,
                    proposed_amount=found_amounts[0] if found_amounts else None,
                    reason=clar_reason,
                    http_request=http_request,
                )
                sim_agent = "Simulation (Account Specialist)"
                total_ms = (time.perf_counter() - chat_start_t0) * 1000.0
                _llm_logger.info(
                    "Chat /api/chat completed user=%s agent=%s models=[simulation] total_latency_ms=%.1f",
                    username,
                    sim_agent,
                    total_ms,
                )
                current_user_message_var.set(None)
                pending_clarification_var.set(None)
                last_llm_calls_var.set(None)
                clar_resp = {
                    "response": response_text,
                    "state": get_user_current_state(username, session),
                    "pending_transfer": False,
                    "queried_transactions": None,
                    "active_agent": sim_agent,
                    "language": effective_language,
                }
                add_to_history(username, request.message, clar_resp["response"])
                return _with_speech_text(clar_resp, effective_language)

            source = "checking" if ("checking" in user_msg or "चालू" in user_msg) else "savings"
            
            # Extract recipient dynamically using phonetic transliteration and fuzzy matching
            matching_users = []
            import difflib
            
            # Translating message to phonetic English to normalize Hindi/Marathi/English scripts
            user_msg_trans = transliterate_devanagari(user_msg)
            all_users = session.exec(select(UserTable)).all()
            
            # Extract candidate words from the transliterated message
            words = re.findall(r"\b\w+\b", user_msg_trans)
            
            # Check exact substring matches in the transliterated sentence first (highest confidence)
            for u in all_users:
                uname = u.username.lower()
                fullname = u.name.lower()
                first_name = fullname.split()[0]
                
                # Transliterate full name in case they exist in database as Devanagari
                fullname_trans = transliterate_devanagari(fullname)
                first_name_trans = transliterate_devanagari(first_name)
                
                if (uname in user_msg_trans or 
                    first_name_trans in user_msg_trans or 
                    fullname_trans in user_msg_trans):
                    if u not in matching_users:
                        matching_users.append(u)
            
            # If no match found via exact substrings, check fuzzy word matching using SequenceMatcher (cutoff 0.75)
            if not matching_users:
                for u in all_users:
                    uname = u.username.lower()
                    fullname = u.name.lower()
                    first_name = fullname.split()[0]
                    
                    fullname_trans = transliterate_devanagari(fullname)
                    first_name_trans = transliterate_devanagari(first_name)
                    
                    for w in words:
                        ratio1 = difflib.SequenceMatcher(None, w, uname).ratio()
                        ratio2 = difflib.SequenceMatcher(None, w, first_name_trans).ratio()
                        max_ratio = max(ratio1, ratio2)
                        
                        if max_ratio > 0.75:
                            if u not in matching_users:
                                matching_users.append(u)

            # Exclude the sender themselves
            matching_users = [u for u in matching_users if u.username != username]
            
            if not matching_users:
                err_msgs = {
                    "en-in": "Error: Could not identify a valid transfer recipient. Please specify the name clearly (e.g. 'Send to Bob' or 'बॉब को पैसे भेजें').",
                    "hi-in": "त्रुटि: मान्य प्राप्तकर्ता की पहचान नहीं हो सकी। कृपया नाम स्पष्ट रूप से बताएं (जैसे 'बॉब को भेजें')।",
                    "mr-in": "त्रुटि: वैध प्राप्तकर्ता ओळखता आला नाही. कृपया नाव स्पष्टपणे सांगा (उदा. 'बॉबला पाठवा')."
                }
                lang_key = (effective_language or "en-in").lower().strip()
                err_msg = err_msgs.get(lang_key if lang_key in ["hi-in", "mr-in"] else "en-in")
                return _with_speech_text(
                    {
                        "response": api_error_msg + err_msg,
                        "state": get_user_current_state(username, session),
                        "pending_transfer": False,
                        "language": effective_language,
                    },
                    effective_language,
                )

            if len(matching_users) > 1:
                # Put in pending state with resolution flag
                approval_info = payment_auth.evaluate_approval(session, username, amount_paise)
                store.set_pending_transfer(
                    username,
                    {
                        "pending_id": secrets.token_urlsafe(16),
                        "created_at": time.time(),
                        "required": approval_info["required"],
                        "reason": approval_info["reason"],
                        "rolling_total_paise": approval_info["rolling_total_paise"],
                        "face_only_max_paise": approval_info["face_only_max_paise"],
                        "face_only_cap_paise": approval_info["face_only_cap_paise"],
                        "pending_recipient_resolution": True,
                        "amount_paise": amount_paise,
                        "source_account": source,
                        "possible_recipients": [{"username": u.username, "name": u.name} for u in matching_users],
                        "attempts": 0,
                        "face_failures": 0,
                        "language": effective_language,
                    },
                    ttl_seconds=payment_auth.PENDING_TRANSFER_TTL_SECONDS,
                )
                
                options_str = " or ".join([f"{u.name} ({u.username})" for u in matching_users])
                if "hi" in (effective_language or "").lower():
                    response_text = api_error_msg + f"[सिमुलेशन मोड] मुझे एक से अधिक प्राप्तकर्ता मिले। क्या आपका मतलब {options_str} से था? कृपया स्पष्ट करें।"
                elif "mr" in (effective_language or "").lower():
                    response_text = api_error_msg + f"[सिम्युलेशन मोड] मला एकापेक्षा जास्त प्राप्तकर्ते आढळले. तुम्हाला {options_str} ला पैसे पाठवायचे आहेत का? कृपया स्पष्ट करा."
                else:
                    response_text = api_error_msg + f"[Simulation Mode] I found multiple matching recipients: {options_str}. Whom did you want to send money to? Please specify their name or username."
            else:
                db_recipient = matching_users[0]
                
                # Put in pending state
                approval_info = payment_auth.evaluate_approval(session, username, amount_paise)
                store.set_pending_transfer(
                    username,
                    {
                        "pending_id": secrets.token_urlsafe(16),
                        "created_at": time.time(),
                        "required": approval_info["required"],
                        "reason": approval_info["reason"],
                        "rolling_total_paise": approval_info["rolling_total_paise"],
                        "face_only_max_paise": approval_info["face_only_max_paise"],
                        "face_only_cap_paise": approval_info["face_only_cap_paise"],
                        "recipient_username": db_recipient.username,
                        "recipient_name": db_recipient.name,
                        "amount_paise": amount_paise,
                        "source_account": source,
                        "attempts": 0,
                        "face_failures": 0,
                        "language": effective_language,
                    },
                    ttl_seconds=payment_auth.PENDING_TRANSFER_TTL_SECONDS,
                )
                
                response_text = api_error_msg + get_simulation_message(
                    "transfer_pending",
                    effective_language,
                    amount=paise_to_rupees_str(amount_paise, symbol="", grouping=False),
                    recipient_name=db_recipient.name,
                    source=source,
                )
                
        elif "transaction" in user_msg or "history" in user_msg or "statement" in user_msg or "लेन" in user_msg or "इतिहास" in user_msg or "व्यवहार" in user_msg:
            # Parse filters from user message for simulation fallback
            filter_type = None
            filter_channel = None
            filter_party = None
            
            msg_lower = user_msg.lower()
            
            # 1. Detect Type
            if any(w in msg_lower for w in ["credit", "received", "credited", "जमा", "क्रेडिट", "मिळाले"]):
                filter_type = "Credit"
            elif any(w in msg_lower for w in ["debit", "sent", "debited", "transfer", "निकासी", "डेबिट", "पाठवले", "खर्च"]):
                filter_type = "Debit"
                
            # 2. Detect Channel
            if any(w in msg_lower for w in ["voice", "speak", "speech", "आवाज", "व्हॉइस", "बोलून"]):
                filter_channel = "Voice"
            elif any(w in msg_lower for w in ["web", "online", "वेब", "ऑनलाईन"]):
                filter_channel = "Web"
                
            # 3. Detect Other Party (filtering user's own transactions by counterparty)
            all_users = session.exec(select(UserTable)).all()
            for u in all_users:
                if u.username != username and (u.username in msg_lower or u.name.lower() in msg_lower):
                    filter_party = u.name.lower()
                    break
            
            # Query and filter - strictly for authenticated user
            query = select(TransactionTable).where(TransactionTable.username == username)
            if filter_type:
                query = query.where(TransactionTable.type == filter_type)
            if filter_channel:
                query = query.where(TransactionTable.channel == filter_channel)
                
            txs = session.exec(query.order_by(TransactionTable.date.desc())).all()
            
            if filter_party:
                txs = [tx for tx in txs if filter_party in tx.description.lower()]
                
            txs = txs[:10]
            
            queried_txs = []
            if not txs:
                filter_desc = []
                if filter_type: filter_desc.append(f"type '{filter_type}'")
                if filter_channel: filter_desc.append(f"channel '{filter_channel}'")
                if filter_party: filter_desc.append(f"involving '{filter_party}'")
                filters_str = " and ".join(filter_desc)
                user_label = "in your history"
                response_text = api_error_msg + (f"No transactions found matching {filters_str} {user_label}." if filters_str else f"No transactions found {user_label}.")
            else:
                user_label = "in your history"
                table = api_error_msg + f"[Simulation Mode] Here are the last {len(txs)} transactions {user_label}:\n\n| Date | Description | Category | Type | Amount |\n| :--- | :--- | :--- | :--- | :--- |\n"
                for tx in txs:
                    sign = "+" if tx.type.lower() == "credit" else "-"
                    tx_amt_paise = int(tx.amount_paise)
                    table += f"| {tx.date} | {tx.description} | {tx.category} | {tx.type} | {sign}{paise_to_rupees_str(tx_amt_paise, grouping=False)} |\n"
                    queried_txs.append({
                        "id": tx.id,
                        "date": tx.date,
                        "type": tx.type,
                        "amount": paise_to_rupees_decimal(tx_amt_paise),
                        "description": tx.description,
                        "category": tx.category
                    })
                response_text = table
        elif any(w in user_msg for w in ["my balance", "check balance", "account balance", "balance", "bal", "बैलेंस", "शिल्लक", "शेष"]) and not any(w in user_msg for w in ["minimum", "mab", "aqb", "rate", "rates", "interest", "slab", "penalty", "charge", "किमान", "न्यूनतम", "दर", "ब्याज", "व्याज", "दंड", "शुल्क"]):
            response_text = api_error_msg + get_simulation_message(
                "balance_details",
                effective_language,
                savings_balance=paise_to_rupees_str(int(db_user.savings_balance_paise), symbol="", grouping=False),
                checking_balance=paise_to_rupees_str(int(db_user.checking_balance_paise), symbol="", grouping=False),
            )
            sim_agent = "Simulation (Account Specialist)"
        elif any(w in user_msg for w in ["my fd", "my fixed deposit", "check fd", "fd status", "fd mature", "maturity", "existing fd", "active fd", "मेरी एफडी", "माझी मुदत ठेव", "माझी एफडी"]) and not any(w in user_msg for w in ["rate", "rates", "interest", "open", "new", "slab", "slabs", "bonus", "senior", "rules", "दर", "ब्याज", "व्याज", "नवीन", "नया", "सूट"]):
            fds = session.exec(select(FixedDepositTable).where(FixedDepositTable.username == username)).all()
            if fds:
                fd = fds[0]
                response_text = api_error_msg + get_simulation_message("fd_details", effective_language, id=fd.id, tenure=fd.tenure, maturity_date=fd.maturity_date)
            else:
                response_text = api_error_msg + get_simulation_message("no_fds", effective_language)
            sim_agent = "Simulation (Fixed Deposit Specialist)"
        else:
            # 100% Offline PostgreSQL RAG Retrieval for Support Queries & Policy Inquiries
            from rag_service import format_policy_date_note, search_knowledge_base
            rag_result = search_knowledge_base(request.message, effective_language)
            if rag_result.get("found"):
                chunks = rag_result.get("chunks") or []
                if chunks:
                    joined_text = " ".join(str(c.get("text") or "").strip() for c in chunks)
                    date_note = format_policy_date_note(rag_result.get("last_updated"))
                    response_text = api_error_msg + f"{joined_text} {date_note}".strip()
                else:
                    response_text = api_error_msg + rag_result["answer"]
                sim_agent = "Simulation (Support Specialist)"
            elif any(w in user_msg for w in ["fd", "fixed deposit", "मुदत", "सावधि"]):
                # Fallback to user's FD records only if RAG found nothing relevant
                fds = session.exec(select(FixedDepositTable).where(FixedDepositTable.username == username)).all()
                if fds:
                    fd = fds[0]
                    response_text = api_error_msg + get_simulation_message("fd_details", effective_language, id=fd.id, tenure=fd.tenure, maturity_date=fd.maturity_date)
                else:
                    response_text = api_error_msg + get_simulation_message("no_fds", effective_language)
                sim_agent = "Simulation (Fixed Deposit Specialist)"
            else:
                if fallback_to_simulation:
                    response_text = get_translated_message("llm_unavailable", effective_language)
                else:
                    response_text = api_error_msg + get_simulation_message("default_welcome", effective_language, name=db_user.name)
                sim_agent = "Simulation (Support Specialist)"
            
        is_tx_query = "transaction" in user_msg or "history" in user_msg or "statement" in user_msg or "लेन" in user_msg or "इतिहास" in user_msg or "व्यवहार" in user_msg
        
        # Determine simulation agent fallback if not set
        if not sim_agent:
            if "send" in user_msg or "transfer" in user_msg or is_tx_query:
                sim_agent = "Simulation (Account Specialist)"
            else:
                sim_agent = "Simulation (Support Specialist)"

        pending_after = store.get_pending_transfer(username)
        if pending_after is not None and (
            old_pending is None or pending_after.get("pending_id") != old_pending.get("pending_id")
        ):
            if old_pending is not None:
                _record_superseded_pending(username, old_pending, http_request)
            response_text = _build_new_pending_transfer_message(pending_after, effective_language)
            _audit_transfer_requested(username, request.message, pending_after, http_request)

        total_ms = (time.perf_counter() - chat_start_t0) * 1000.0
        _llm_logger.info(
            "Chat /api/chat completed user=%s agent=%s models=[simulation] total_latency_ms=%.1f",
            username,
            sim_agent,
            total_ms,
        )
        current_user_message_var.set(None)
        pending_clarification_var.set(None)
        last_llm_calls_var.set(None)

        resp = _attach_pending_metadata(
            {
                "response": response_text,
                "state": get_user_current_state(username, session),
                "pending_transfer": pending_after is not None,
                "queried_transactions": queried_txs if is_tx_query else None,
                "active_agent": sim_agent,
                "language": effective_language,
            },
            username,
            session,
            effective_language,
        )
        add_to_history(username, request.message, resp["response"])
        return resp


@router.post("/api/transfers/approve-face")
async def approve_pending_transfer_with_face(
    request: FacePaymentApproveRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user),
):
    start_time = time.perf_counter()
    username = current_user.lower().strip()
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    enforce_rate_limit(
        bucket="payment_approval",
        username=username,
        limit=PAYMENT_APPROVAL_RATE_LIMIT_MAX,
        window_seconds=PAYMENT_APPROVAL_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/transfers/approve-face",
        channel="voice",
        request=http_request,
    )

    store = get_state_store()
    tx_info = store.get_pending_transfer(username)
    if not tx_info or tx_info.get("pending_id") != request.pending_id:
        raise HTTPException(status_code=404, detail="Pending transfer not found.")

    if tx_info.get("pending_recipient_resolution"):
        raise HTTPException(status_code=400, detail="Please specify the transfer recipient first.")

    if _is_pending_expired(tx_info):
        store.delete_pending_transfer(username)
        record_audit_event(
            "transfer_expired",
            username=username,
            channel="voice",
            request=http_request,
            details={
                "pending_id": tx_info.get("pending_id"),
                "amount_paise": tx_info.get("amount_paise"),
                "recipient": tx_info.get("recipient_username"),
            },
        )
        raise HTTPException(status_code=410, detail="This transfer request expired. Please ask again.")

    if not request.confirmed:
        raise HTTPException(status_code=400, detail="Confirmation required.")

    amount_paise = int(tx_info["amount_paise"])
    source = tx_info["source_account"]
    recipient_uname = tx_info["recipient_username"]
    lang = tx_info.get("language") or "en-in"

    rolling_total_paise = payment_auth.compute_face_only_rolling_total_paise(session, username)
    required = payment_auth.required_approval(session, username, amount_paise)
    method_used = required

    if required == "face+mpin":
        if not request.mpin or not request.mpin.strip():
            payment_auth.log_payment_approval(
                username=username,
                amount_paise=amount_paise,
                channel="voice",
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
                "transfer_rejected",
                username=username,
                channel="voice",
                request=http_request,
                details={"reason": "wrong_mpin", "amount_paise": amount_paise, "recipient": recipient_uname, "channel": "voice"},
            )
            raise HTTPException(status_code=400, detail="MPIN required for this transfer.")

        locked_mpin, secs_mpin = is_mpin_locked(user)
        if locked_mpin:
            mins_mpin = max(1, math.ceil(secs_mpin / 60))
            payment_auth.log_payment_approval(
                username=username,
                amount_paise=amount_paise,
                channel="voice",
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
                "transfer_rejected",
                username=username,
                channel="voice",
                request=http_request,
                details={"reason": "locked", "amount_paise": amount_paise, "recipient": recipient_uname, "channel": "voice"},
            )
            raise HTTPException(
                status_code=423,
                detail=f"Transfers are temporarily locked. Try again in {mins_mpin} minutes.",
            )

    try:
        face_res = await payment_auth.verify_payment_face_frames(
            session,
            user,
            request.frames,
            amount_paise=amount_paise,
            channel="voice",
            required=required,
            method_used=method_used,
            rolling_total_paise=rolling_total_paise,
            start_time=start_time,
            pending_info=tx_info,
        )
    except payment_auth.PaymentFaceError as pfe:
        reason_map = {
            "face_not_verified": "liveness_failed",
            "face_not_recognised": "face_not_recognised",
            "no_face": "face_not_recognised",
        }
        record_audit_event(
            "transfer_rejected",
            username=username,
            channel="voice",
            request=http_request,
            details={
                "reason": reason_map.get(pfe.code, "face_not_recognised"),
                "amount_paise": amount_paise,
                "recipient": recipient_uname,
                "channel": "voice",
            },
        )
        raise
    except HTTPException as exc:
        record_audit_event(
            "transfer_rejected",
            username=username,
            channel="voice",
            request=http_request,
            details={
                "reason": "locked" if exc.status_code == 423 else "face_not_recognised",
                "amount_paise": amount_paise,
                "recipient": recipient_uname,
                "channel": "voice",
            },
        )
        raise

    identity_result = "pass" if face_res.identity_passed else "fail"
    liveness_result = "pass" if face_res.liveness_passed else "fail"
    reset_face_failures(session, username)

    if required == "face+mpin":
        def save_mpin_hash(hashed):
            user.mpin = hashed
            session.add(user)
            session.commit()

        try:
            check_mpin_with_lockout(session, user, request.mpin, on_success_callback=save_mpin_hash)
        except HTTPException as exc:
            payment_auth.log_payment_approval(
                username=username,
                amount_paise=amount_paise,
                channel="voice",
                required=required,
                method_used=method_used,
                identity_result=identity_result,
                liveness_result=liveness_result,
                best_similarity=face_res.best_similarity,
                liveness_score=face_res.liveness_score,
                rolling_total_paise=rolling_total_paise,
                outcome="mpin_locked" if exc.status_code == 423 else "incorrect_mpin",
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            )
            record_audit_event(
                "transfer_rejected",
                username=username,
                channel="voice",
                request=http_request,
                details={
                    "reason": "locked" if exc.status_code == 423 else "wrong_mpin",
                    "amount_paise": amount_paise,
                    "recipient": recipient_uname,
                    "channel": "voice",
                },
            )
            raise

    # Single use: atomically claim the pending transfer BEFORE executing the debit
    claimed = store.claim_pending_transfer(username, request.pending_id)
    if not claimed:
        raise HTTPException(status_code=404, detail="Pending transfer not found.")
    auth_method = required

    try:
        result = execute_transfer(
            session=session,
            sender_username=username,
            recipient_username=recipient_uname,
            amount_paise=amount_paise,
            source_account=source,
            channel="voice",
            auth_method=auth_method,
        )
    except TransferError as e:
        payment_auth.log_payment_approval(
            username=username,
            amount_paise=amount_paise,
            channel="voice",
            required=required,
            method_used=method_used,
            identity_result=identity_result,
            liveness_result=liveness_result,
            best_similarity=face_res.best_similarity,
            liveness_score=face_res.liveness_score,
            rolling_total_paise=rolling_total_paise,
            outcome="transfer_error",
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )
        record_audit_event(
            "transfer_rejected",
            username=username,
            channel="voice",
            request=http_request,
            details={
                "reason": _classify_transfer_error(e),
                "amount_paise": amount_paise,
                "recipient": recipient_uname,
                "channel": "voice",
            },
        )
        raise HTTPException(status_code=400, detail=str(e))

    response_text = _build_transfer_success_message(
        auth_method,
        lang,
        amount_paise=amount_paise,
        recipient_name=result["recipient_name"],
        source=source,
        new_balance_paise=result["new_balance_paise"],
    )
    store.append_chat_messages(username, AIMessage(content=response_text))

    payment_auth.log_payment_approval(
        username=username,
        amount_paise=amount_paise,
        channel="voice",
        required=required,
        method_used=method_used,
        identity_result=identity_result,
        liveness_result=liveness_result,
        best_similarity=face_res.best_similarity,
        liveness_score=face_res.liveness_score,
        rolling_total_paise=rolling_total_paise,
        outcome="approved",
        elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
    )
    record_audit_event(
        "transfer_approved",
        username=username,
        channel="voice",
        request=http_request,
        details={
            "method": auth_method,
            "amount_paise": amount_paise,
            "recipient": recipient_uname,
            "channel": "voice",
            "tx_id": result.get("tx_id"),
        },
    )

    return {
        "success": True,
        "response": response_text,
        "state": get_user_current_state(username, session),
        "pending_transfer": False,
        "auth_method": auth_method,
        "language": lang,
    }


@router.post("/api/transfers/cancel")
async def cancel_pending_transfer_endpoint(
    request: CancelPendingTransferRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user),
):
    username = current_user.lower().strip()
    store = get_state_store()
    tx_info = store.claim_pending_transfer(username, request.pending_id)
    if not tx_info:
        raise HTTPException(status_code=404, detail="Pending transfer not found.")

    lang = tx_info.get("language") or "en-in"

    msg = get_translated_message("transfer_cancelled", lang)
    store.append_chat_messages(username, AIMessage(content=msg))
    record_audit_event(
        "transfer_cancelled",
        username=username,
        channel="voice",
        request=http_request,
        details={
            "pending_id": tx_info.get("pending_id"),
            "amount_paise": tx_info.get("amount_paise"),
            "recipient": tx_info.get("recipient_username"),
        },
    )

    return {
        "success": True,
        "response": msg,
        "state": get_user_current_state(username, session),
        "pending_transfer": False,
        "language": lang,
    }
