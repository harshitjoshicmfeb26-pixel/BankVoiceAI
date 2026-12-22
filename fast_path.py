"""
Deterministic, LLM-free fast path for simple, unambiguous account requests:
  a) Balance enquiry (English + existing Hindi/Marathi keywords)
  b) Transaction history ("last N transactions" / "transaction history")
  c) Simple transfers ("send/pay/transfer <amount> to <name>", optional "from savings/checking")

Reuses shared domain logic in assistant.py, money.py, utils.py, payment_auth.py, and translations.py.
Whenever anything is ambiguous, unrecognized, contains extra clauses/instructions, or fails validation,
returns None so /api/chat falls back to the normal LLM graph.
"""

import logging
import re
from typing import Optional

from sqlmodel import Session

from assistant import (
    fetch_user_balances_paise,
    fetch_user_transactions,
    format_transaction_history_markdown,
    prepare_pending_transfer,
)
from money import paise_to_rupees_str, to_paise
from translations import get_translated_message
from utils import _DEVANAGARI_DIGITS, ground_transfer_amount, normalize_spoken_digits

FAST_ACTIVE_AGENT = "Account Specialist (fast)"
_fast_logger = logging.getLogger("bankvoiceai.llm")

_EXTRA_CLAUSE_RE = re.compile(
    r"(?:[\r\n;]|"
    r"\b(?:ignore|previous|instructions?|system|prompt|rules?|pretend|disregard|"
    r"override|jailbreak|also|then|except|instead|actually|not|no|nahin|nahi|"
    r"nako|galat|wrong|matlab)\b|"
    r"(?:^|\s)(?:नहीं|नको|गलत|नाही)(?=\s|$))",
    re.IGNORECASE,
)

_BALANCE_DISALLOWED = frozenset({
    "send", "pay", "transfer", "fd", "fds", "fixed", "deposit", "deposits",
    "rate", "rates", "interest", "minimum", "mab", "aqb", "penalty", "charge",
    "charges", "fee", "fees", "transaction", "transactions", "history",
    "statement", "loan", "loans", "branch", "branches", "timings", "timing",
    "hours", "card", "cards", "दर", "ब्याज", "व्याज", "न्यूनतम", "किमान",
    "मुदत", "सावधि",
})
_BALANCE_TRIGGERS = frozenset({"balance", "balances", "बैलेंस", "शिल्लक", "शेष"})
_BALANCE_ALLOWED_WORDS = frozenset({
    "what", "whats", "what's", "is", "are", "my", "the", "current", "check",
    "show", "tell", "get", "me", "please", "kindly", "account", "accounts",
    "bank", "savings", "checking", "in", "do", "i", "have", "how", "much",
    "money", "balance", "balances", "ka", "ki", "ke", "mera", "meri", "mere",
    "kitna", "kitni", "hai", "he", "kya", "batao", "bataiye", "dekho",
    "dikhao", "khata", "khate", "majhi", "majha", "maza", "shillak", "kiti",
    "ahe", "aahe", "sanga",
    "मेरा", "मेरी", "मेरे", "बैलेंस", "खाता", "खाते", "का", "की", "के",
    "कितना", "कितनी", "है", "क्या", "बताओ", "बताइए", "दिखाओ", "शेष",
    "राशि", "माझे", "माझी", "शिल्लक", "किती", "आहे", "सांगा",
})

_TX_DISALLOWED = frozenset({
    "credit", "debit", "credited", "debited", "received", "sent", "voice",
    "web", "online", "send", "pay", "transfer", "balance", "balances",
    "fd", "fixed", "deposit", "rate", "rates", "interest", "to", "from",
    "since", "between", "yesterday", "today", "week", "month", "year",
    "जमा", "निकासी", "मिळाले", "पाठवले", "आवाज", "व्हॉइस",
})
_TX_TRIGGERS = frozenset({
    "transaction", "transactions", "history", "statement",
    "लेन", "लेनदेन", "इतिहास", "व्यवहार",
})
_TX_ALLOWED_WORDS = frozenset({
    "show", "me", "my", "the", "get", "list", "view", "check", "give",
    "please", "kindly", "last", "recent", "latest", "bank", "mini",
    "transaction", "transactions", "history", "statement", "of", "all",
    "mera", "mere", "meri", "pichle", "aakhri", "dikhao", "batao",
    "majhe", "shevatche", "vyavahar",
    "मेरा", "मेरे", "इतिहास", "व्यवहार", "लेन", "देन", "लेनदेन",
    "पिछले", "दिखाओ", "बताओ", "माझे", "शेवटचे",
})

_TRANSFER_CMD_RE = re.compile(
    r"^(?:(?:please|kindly|can\s+you|could\s+you|hey)\s+)*"
    r"(?:send|pay|transfer)\s+"
    r"(?P<amt>(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?(?:\s*(?:rupees?|rupaye|rs\.?|inr))?)"
    r"(?:\s+from\s+(?:my\s+)?(?P<src_before>savings|checking)(?:\s+account)?)?"
    r"\s+to\s+"
    r"(?P<recip>[a-zA-Z0-9_.\s'-]+?)"
    r"(?:\s+from\s+(?:my\s+)?(?P<src_after>savings|checking)(?:\s+account)?)?"
    r"(?:\s+please)?\s*[.?!]*$",
    re.IGNORECASE,
)
_UNIT_STRIP_RE = re.compile(r"\b(?:rupees?|rupaye|rs\.?|inr)\b|₹", re.IGNORECASE)
_CLEAN_TOKEN_RE = re.compile(r"[^\w\s\u0900-\u097F']+")


def _log_fast_path(hit: bool, reason: str) -> None:
    _fast_logger.info("Chat fast_path=%s reason=%s", "hit" if hit else "miss", reason)


def _match_balance_enquiry(raw_message: str) -> bool:
    cleaned = _CLEAN_TOKEN_RE.sub(" ", (raw_message or "").lower()).strip()
    tokens = cleaned.split()
    if not tokens:
        return False
    token_set = set(tokens)
    if token_set & _BALANCE_DISALLOWED:
        return False
    if not ((token_set & _BALANCE_TRIGGERS) or ("how much money" in " ".join(tokens))):
        return False
    return all(tok in _BALANCE_ALLOWED_WORDS for tok in tokens)


def _match_transaction_history(raw_message: str) -> Optional[int]:
    translated = (raw_message or "").translate(_DEVANAGARI_DIGITS)
    norm = normalize_spoken_digits(translated.lower().strip())
    # Treat hyphen in लेन-देन as space so tokens match cleanly
    norm = norm.replace("लेन-देन", "लेनदेन")
    cleaned = _CLEAN_TOKEN_RE.sub(" ", norm).strip()
    tokens = cleaned.split()
    if not tokens:
        return None
    token_set = set(tokens)
    if token_set & _TX_DISALLOWED:
        return None
    if not (token_set & _TX_TRIGGERS):
        return None

    limit_val: Optional[int] = None
    for tok in tokens:
        if tok.isdigit():
            if limit_val is not None:
                return None  # more than one number -> ambiguous
            num = int(tok)
            if not (1 <= num <= 50):
                return None
            limit_val = num
        elif tok not in _TX_ALLOWED_WORDS:
            return None

    return 10 if limit_val is None else limit_val


def _parse_transfer_command(raw_message: str) -> tuple[Optional[tuple[int, str, str]], str]:
    msg = (raw_message or "").strip()
    m = _TRANSFER_CMD_RE.match(msg)
    if not m:
        return None, "no_match"

    src_before = m.group("src_before")
    src_after = m.group("src_after")
    if src_before and src_after:
        return None, "ambiguous_source"
    source = (src_before or src_after or "savings").lower()

    raw_amt = _UNIT_STRIP_RE.sub("", m.group("amt") or "").strip()
    try:
        amount_paise = to_paise(raw_amt, allow_zero=False)
    except ValueError:
        return None, "invalid_amount"

    grounded, _nums, ground_reason = ground_transfer_amount(raw_message, amount_paise)
    if not grounded:
        return None, ground_reason

    recipient = re.sub(r"\s+", " ", (m.group("recip") or "").strip()).strip(".")
    if not recipient or any(ch.isdigit() for ch in recipient):
        return None, "invalid_recipient"
    if re.search(r"\b(?:and|or)\b", recipient, re.IGNORECASE):
        return None, "extra_clauses"

    return (amount_paise, recipient, source), "transfer"


def try_handle_fast_path(
    session: Session,
    username: str,
    raw_message: str,
    effective_language: str,
) -> Optional[dict]:
    """
    Attempt to fulfill a simple, unambiguous account query without invoking an LLM.
    Returns a structured action dict on hit, or None to fall back to the LLM/graph path.
    """
    if _EXTRA_CLAUSE_RE.search(raw_message or ""):
        _log_fast_path(False, "extra_clauses")
        return None

    if _match_balance_enquiry(raw_message):
        balances = fetch_user_balances_paise(session, username)
        if balances is None:
            _log_fast_path(False, "user_not_found")
            return None
        savings_paise, checking_paise = balances
        reply = get_translated_message(
            "fast_balance_summary",
            effective_language,
            savings_balance=paise_to_rupees_str(savings_paise, symbol="", grouping=False),
            checking_balance=paise_to_rupees_str(checking_paise, symbol="", grouping=False),
        )
        _log_fast_path(True, "balance")
        return {
            "kind": "reply",
            "reason": "balance",
            "response_text": reply,
            "queried_transactions": None,
            "active_agent": FAST_ACTIVE_AGENT,
        }

    tx_limit = _match_transaction_history(raw_message)
    if tx_limit is not None:
        tx_list, _err = fetch_user_transactions(session, username, limit=tx_limit)
        if tx_list is None:
            _log_fast_path(False, "user_not_found")
            return None
        if not tx_list:
            reply = get_translated_message("fast_no_txs", effective_language)
        else:
            header = get_translated_message("fast_tx_header", effective_language, count=len(tx_list))
            reply = format_transaction_history_markdown(tx_list, header_prefix=header)
        _log_fast_path(True, "transactions")
        return {
            "kind": "reply",
            "reason": "transactions",
            "response_text": reply,
            "queried_transactions": tx_list,
            "active_agent": FAST_ACTIVE_AGENT,
        }

    parsed, parse_reason = _parse_transfer_command(raw_message)
    if parsed is None:
        _log_fast_path(False, parse_reason)
        return None

    amount_paise, recipient_query, source = parsed
    prep = prepare_pending_transfer(
        session,
        username,
        recipient_query,
        amount_paise,
        source_account=source,
        raw_user_message=raw_message,
        effective_language=effective_language,
        allow_llm_recipient_resolution=False,
        min_partial_recipient_len=3,
    )

    if prep["status"] == "pending":
        _log_fast_path(True, "transfer")
        return {
            "kind": "pending",
            "reason": "transfer",
            "pending": prep["pending"],
            "queried_transactions": None,
            "active_agent": FAST_ACTIVE_AGENT,
        }

    if prep["status"] == "error" and prep.get("reason") in {
        "voice_per_tx_cap",
        "voice_daily_cap",
        "mpin_locked",
        "insufficient_funds",
        "self_transfer",
    }:
        err_reason = prep["reason"]
        _log_fast_path(True, f"transfer_{err_reason}")
        msg = prep["message"]
        if msg.startswith("Error: "):
            msg = msg[len("Error: "):]
        return {
            "kind": "reply",
            "reason": f"transfer_{err_reason}",
            "response_text": msg,
            "queried_transactions": None,
            "active_agent": FAST_ACTIVE_AGENT,
        }

    _log_fast_path(False, prep.get("reason", "fallback"))
    return None
