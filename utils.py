import re
import math
import secrets
import jwt
import datetime
import os
import logging
import time
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Optional
from fastapi import HTTPException, Header, Depends
from sqlalchemy import text
from sqlmodel import Session, select
from models import UserTable, TransactionTable, FixedDepositTable
from money import paise_to_rupees_decimal, to_paise
from database import get_db_session
from state_store import get_state_store

# Setup logger for security events
logger = logging.getLogger("bankvoiceai.security")

def transliterate_devanagari(text: str) -> str:
    char_map = {
        'अ': 'a', 'आ': 'a', 'इ': 'i', 'ई': 'i', 'उ': 'u', 'ऊ': 'u', 'ऋ': 'r', 
        'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au',
        'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'n',
        'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'n',
        'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
        'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
        'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
        'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v', 'श': 'sh', 'ष': 'sh', 'स': 's', 'ह': 'h',
        'ा': 'a', 'ि': 'i', 'ी': 'i', 'ु': 'u', 'ू': 'u', 'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au',
        'ॉ': 'o', 'ं': 'n', 'ः': 'h', 'ॅ': 'e', '्': ''
    }
    return "".join(char_map.get(c, c) for c in text)

def check_passphrase_similarity(registered: str, spoken: str) -> bool:
    if not registered or not spoken:
        return False
        
    # Clean and normalize strings
    reg_clean = re.sub(r"[^\w\s]", "", registered.lower()).strip()
    spk_clean = re.sub(r"[^\w\s]", "", spoken.lower()).strip()
    
    # Enforce minimum length on spoken passphrase to avoid single-word / fragment logins
    if len(spk_clean) < 6:
        return False
        
    # 1. Exact match or spoken sentence contains full registered passphrase
    # (Notice: dropped `spk_clean in reg_clean` which allowed matching single word fragments like "my")
    if reg_clean == spk_clean or reg_clean in spk_clean:
        return True
        
    # 2. Word overlap (Jaccard similarity on unique words)
    reg_words = set(reg_clean.split())
    spk_words = set(spk_clean.split())
    
    if reg_words and spk_words and len(spk_words) >= 2:
        intersection = reg_words.intersection(spk_words)
        jaccard_ratio = len(intersection) / len(reg_words)
        if jaccard_ratio >= 0.75:
            return True
            
    # 3. Character sequence similarity (difflib SequenceMatcher ratio)
    import difflib
    char_ratio = difflib.SequenceMatcher(None, reg_clean, spk_clean).ratio()
    if char_ratio >= 0.75:
        return True
        
    return False

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _is_allowed_name_char(ch: str) -> bool:
    if ch in (" ", ".", "'", "-"):
        return True
    return unicodedata.category(ch).startswith(("L", "M"))


def sanitize_display_name(name: str, max_len: int = 60) -> str:
    """Keep only letters (any script + combining marks), spaces, dots, apostrophes, hyphens; collapse whitespace; cap length."""
    if not name:
        return ""
    filtered = "".join(ch if _is_allowed_name_char(ch) else (" " if ch.isspace() else "") for ch in name)
    return " ".join(filtered.split())[:max_len]


def is_valid_display_name(name: str) -> bool:
    """Validate registration display name characters and require at least one letter."""
    if not name or not name.strip():
        return False
    if not all(_is_allowed_name_char(ch) for ch in name):
        return False
    return any(unicodedata.category(ch).startswith("L") for ch in name)


def normalize_spoken_digits(text: str) -> str:
    word_to_digit = {
        # English
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        # Hindi
        "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
        "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9",
        # Marathi (in addition to shared शून्य, एक, तीन, चार, सात, आठ)
        "दोन": "2", "पाच": "5", "सहा": "6", "नऊ": "9",
    }

    text = text.translate(_DEVANAGARI_DIGITS).lower().strip()
    text = re.sub(r"[,\-\.\?।]", " ", text)
    
    words = text.split()
    
    converted_words = []
    for w in words:
        if w in word_to_digit:
            converted_words.append(word_to_digit[w])
        else:
            converted_words.append(w)
            
    result = []
    current_digits = []
    
    for word in converted_words:
        if word.isdigit():
            current_digits.append(word)
        else:
            if current_digits:
                result.append("".join(current_digits))
                current_digits = []
            result.append(word)
    if current_digits:
        result.append("".join(current_digits))
        
    return " ".join(result)


_AMOUNT_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    # Hindi (Devanagari + Romanised)
    "शून्य": 0, "shunya": 0,
    "एक": 1, "ek": 1,
    "दो": 2,
    "तीन": 3, "teen": 3,
    "चार": 4, "char": 4,
    "पांच": 5, "पाँच": 5, "panch": 5, "paanch": 5,
    "छह": 6, "छः": 6, "chhah": 6, "che": 6,
    "सात": 7, "saat": 7,
    "आठ": 8, "aath": 8,
    "नौ": 9, "nau": 9,
    "दस": 10, "das": 10,
    "ग्यारह": 11, "gyarah": 11,
    "बारह": 12, "barah": 12,
    "पंद्रह": 15, "pandrah": 15,
    # Marathi (Devanagari + Romanised)
    "दोन": 2, "don": 2,
    "पाच": 5, "pach": 5,
    "सहा": 6, "saha": 6,
    "नऊ": 9,
    "दहा": 10, "daha": 10,
}

_AMOUNT_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "बीस": 20, "bees": 20, "वीस": 20, "vees": 20,
    "पच्चीस": 25, "pachis": 25, "pachees": 25,
    "तीस": 30, "tees": 30,
    "चालीस": 40, "chalis": 40,
    "पचास": 50, "pachas": 50, "पन्नास": 50, "pannas": 50,
    "साठ": 60, "saath": 60,
    "सत्तर": 70, "sattar": 70,
    "अस्सी": 80, "assi": 80,
    "नब्बे": 90, "nabbe": 90,
}

_AMOUNT_SCALES = {
    "hundred": 100, "सौ": 100, "sau": 100, "शंभर": 100, "shambhar": 100,
    "thousand": 1000, "हजार": 1000, "हज़ार": 1000, "hazaar": 1000, "hajar": 1000,
    "lakh": 100000, "lakhs": 100000, "lac": 100000, "lacs": 100000, "लाख": 100000,
    "million": 1000000, "millions": 1000000,
}

_CORRECTION_WORDS = frozenset({
    "not", "no", "nahin", "nahi", "nako", "galat", "wrong", "instead", "actually", "matlab",
    "नहीं", "नको", "गलत", "मतलब", "नाही", "नही",
})


def _tokenize_for_amount_grounding(text: str) -> list[str]:
    cleaned = (text or "").translate(_DEVANAGARI_DIGITS).lower().strip()
    # Strip commas inside numbers (e.g. 1,500 -> 1500) and detach currency markers
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"(?:₹|\brs\.?|\binr\b)\s*(?=\d)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[,!?।:;\"'()]+", " ", cleaned)
    # Strip trailing period from non-numeric words while preserving decimals like 200.50
    tokens = []
    for raw_tok in cleaned.split():
        tok = raw_tok.strip(".")
        if tok:
            tokens.append(tok)
    return tokens


def extract_message_amounts_and_corrections(text: str) -> tuple[list[Decimal], bool]:
    """
    Extract all numeric amounts (digits, commas, currency forms, English/Hindi/Marathi
    number words with multipliers) from a user message as exact Decimal rupee values,
    and detect whether a correction or negation word appears near any number.
    """
    tokens = _tokenize_for_amount_grounding(text)
    amounts: list[Decimal] = []
    number_token_indices: list[int] = []

    phrase_active = False
    phrase_total = Decimal(0)
    phrase_current = Decimal(0)
    phrase_is_raw_digit = False
    phrase_start_idx = -1
    phrase_end_idx = -1

    def flush_phrase() -> None:
        nonlocal phrase_active, phrase_total, phrase_current, phrase_is_raw_digit, phrase_start_idx, phrase_end_idx
        if phrase_active:
            raw_dec = phrase_total + phrase_current
            norm_dec = (
                Decimal(int(raw_dec))
                if raw_dec == raw_dec.to_integral_value()
                else Decimal(format(raw_dec.normalize(), "f"))
            )
            amounts.append(norm_dec)
            number_token_indices.extend(range(phrase_start_idx, phrase_end_idx + 1))
        phrase_active = False
        phrase_total = Decimal(0)
        phrase_current = Decimal(0)
        phrase_is_raw_digit = False
        phrase_start_idx = -1
        phrase_end_idx = -1

    n_tokens = len(tokens)
    for idx, tok in enumerate(tokens):
        next_tok = tokens[idx + 1] if idx + 1 < n_tokens else ""

        # Raw numeric token (e.g. "200", "1500", "200.50")
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            try:
                val = Decimal(tok)
            except InvalidOperation:
                flush_phrase()
                continue
            if phrase_active:
                flush_phrase()
            phrase_active = True
            phrase_current = val
            phrase_is_raw_digit = True
            phrase_start_idx = idx
            phrase_end_idx = idx
            continue

        # Context-aware "a" ("a hundred") and Romanised "do" ("do sau", "do hazaar")
        word_val: Optional[int] = None
        if tok == "a" and next_tok in _AMOUNT_SCALES:
            word_val = 1
        elif tok == "do" and (next_tok in _AMOUNT_SCALES or next_tok in {"rupees", "rupee", "rupaye", "rs"}):
            word_val = 2
        elif tok in _AMOUNT_ONES:
            word_val = _AMOUNT_ONES[tok]

        if word_val is not None:
            if phrase_active:
                if phrase_is_raw_digit or (0 < phrase_current < 20):
                    flush_phrase()
                elif phrase_current % 10 != 0 and phrase_current < 100:
                    flush_phrase()
            if not phrase_active:
                phrase_active = True
                phrase_start_idx = idx
            phrase_current += Decimal(word_val)
            phrase_is_raw_digit = False
            phrase_end_idx = idx
            continue

        if tok in _AMOUNT_TENS:
            ten_val = _AMOUNT_TENS[tok]
            if phrase_active and (phrase_is_raw_digit or (phrase_current % 100 != 0)):
                flush_phrase()
            if not phrase_active:
                phrase_active = True
                phrase_start_idx = idx
            phrase_current += Decimal(ten_val)
            phrase_is_raw_digit = False
            phrase_end_idx = idx
            continue

        if tok in _AMOUNT_SCALES:
            scale = Decimal(_AMOUNT_SCALES[tok])
            if not phrase_active:
                phrase_active = True
                phrase_current = Decimal(1)
                phrase_start_idx = idx
            if scale == Decimal(100):
                phrase_current = (phrase_current if phrase_current != 0 else Decimal(1)) * Decimal(100)
            else:
                base = phrase_current if phrase_current != 0 else Decimal(1)
                phrase_total += base * scale
                phrase_current = Decimal(0)
            phrase_is_raw_digit = False
            phrase_end_idx = idx
            continue

        # Allow "and" inside a number phrase (e.g. "two hundred and fifty")
        if tok == "and" and phrase_active and (next_tok in _AMOUNT_ONES or next_tok in _AMOUNT_TENS):
            phrase_end_idx = idx
            continue

        flush_phrase()

    flush_phrase()

    num_idx_set = set(number_token_indices)
    correction_near = False
    for idx, tok in enumerate(tokens):
        if tok in _CORRECTION_WORDS:
            if any(abs(idx - n_idx) <= 5 for n_idx in num_idx_set):
                correction_near = True
                break

    return amounts, correction_near


def ground_transfer_amount(raw_message: str, tool_amount_paise: int) -> tuple[bool, list[Decimal], str]:
    """
    Verify that tool_amount_paise corresponds to a single unambiguous number present
    in raw_message (exact integer paise comparison) and that no correction/negation word
    sits near a number.
    """
    if not isinstance(tool_amount_paise, int) or isinstance(tool_amount_paise, bool):
        raise TypeError(f"tool_amount_paise must be int, got {type(tool_amount_paise).__name__}")

    found_amounts, correction_near = extract_message_amounts_and_corrections(raw_message)
    if correction_near:
        return False, found_amounts, "correction_near_number"

    unique_paise: list[int] = []
    for amt in found_amounts:
        try:
            amt_paise = to_paise(amt)
        except ValueError:
            return False, found_amounts, "invalid_amount"
        if amt_paise not in unique_paise:
            unique_paise.append(amt_paise)

    if len(unique_paise) != 1:
        reason = "no_amount" if not unique_paise else "multiple_amounts"
        return False, found_amounts, reason

    if unique_paise[0] != tool_amount_paise:
        return False, found_amounts, "amount_mismatch"

    return True, found_amounts, "ok"

def get_user_current_state(username: str, session: Session):
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User profile not found")
        
    txs = session.exec(select(TransactionTable).where(TransactionTable.username == username).order_by(TransactionTable.date.desc())).all()
    fds = session.exec(select(FixedDepositTable).where(FixedDepositTable.username == username)).all()
    
    return {
        "balances": {
            "savings": paise_to_rupees_decimal(int(user.savings_balance_paise)),
            "checking": paise_to_rupees_decimal(int(user.checking_balance_paise)),
        },
        "transactions": [
            {
                "id": tx.id,
                "date": tx.date,
                "type": tx.type,
                "amount": paise_to_rupees_decimal(int(tx.amount_paise)),
                "description": tx.description,
                "category": tx.category,
            }
            for tx in txs
        ],
        "fixed_deposits": [
            {
                "id": fd.id,
                "principal_amount": paise_to_rupees_decimal(int(fd.principal_amount_paise)),
                "interest_rate": fd.interest_rate,
                "tenure": fd.tenure,
                "booking_date": fd.booking_date,
                "maturity_date": fd.maturity_date,
                "status": fd.status
            }
            for fd in fds
        ]
    }

def log_token_usage(agent_name: str, usage_metadata: dict):
    if not usage_metadata:
        return
    import datetime
    import json
    log_file = "token_usage.log"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "agent": agent_name,
        "input_tokens": usage_metadata.get("input_tokens", 0),
        "output_tokens": usage_metadata.get("output_tokens", 0),
        "total_tokens": usage_metadata.get("total_tokens", 0)
    }
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
        print(f"[{timestamp}] [Token Usage] {agent_name}: Input={log_entry['input_tokens']}, Output={log_entry['output_tokens']}, Total={log_entry['total_tokens']}", flush=True)
    except Exception as e:
        print(f"Failed to write token log: {e}", flush=True)


# ==========================================
# CREDENTIAL HASHING & AUTomigration (Argon2id)
# ==========================================
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

# Initialize global PasswordHasher for Argon2id
ph = PasswordHasher()

def hash_credential(plain_val: str) -> str:
    """
    Normalises via Unicode NFKC and hashes a plain text credential using Argon2id.
    """
    if not plain_val:
        return ""
    norm = unicodedata.normalize("NFKC", plain_val.strip())
    return ph.hash(norm)

def verify_credential(entered_val: str, stored_val: str, on_success_callback=None) -> bool:
    """
    Verifies an entered plain text credential against a stored value (NFKC-normalised).
    Supports auto-migration from legacy plaintext values.
    
    If verification succeeds and the stored value is legacy plaintext, 
    the callback 'on_success_callback(hashed_value)' is triggered to persist the hash.
    """
    if not entered_val or not stored_val:
        return False
        
    entered_clean = unicodedata.normalize("NFKC", entered_val.strip())
    stored_clean = stored_val.strip()
    
    # 1. Check if the stored value is an Argon2id hash
    if stored_clean.startswith("$argon2id$"):
        try:
            ph.verify(stored_clean, entered_clean)
            return True
        except VerifyMismatchError:
            return False
        except Exception as e:
            print(f"Argon2 verification error: {e}")
            return False
            
    # 2. Legacy Plaintext Fallback (Case-insensitive check for answers, case-sensitive otherwise)
    is_match = (entered_clean == stored_clean) or (entered_clean.lower() == stored_clean.lower())
    
    if is_match:
        # Auto-migrate: hash the plaintext and execute the callback to update the database
        if on_success_callback:
            try:
                hashed = ph.hash(entered_clean)
                on_success_callback(hashed)
                print("Credential automatically migrated to secure Argon2id hash.")
            except Exception as e:
                print(f"Auto-migration hash save warning: {e}")
        return True
        
    return False


# ==========================================
# SHARED MPIN & SECURITY ANSWER LOCKOUT HELPERS
# ==========================================
MPIN_MAX_FAILURES = 5
MPIN_LOCK_MINUTES = 15
ANSWER_MAX_FAILURES = 5
ANSWER_LOCK_MINUTES = 15
FACE_MAX_FAILURES = 5
FACE_LOCK_MINUTES = 15
DEFAULT_FACE_MATCH_THRESHOLD = 0.36
DEFAULT_PASSIVE_LIVENESS_MIN_SCORE = 0.5


def _load_bounded_float_env(env_name: str, default_value: float) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default_value
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %.2f", env_name, raw, default_value)
        return default_value
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        logger.warning(
            "Out-of-range %s=%r (must be between 0 and 1); falling back to %.2f",
            env_name,
            raw,
            default_value,
        )
        return default_value
    return value


def _load_face_match_threshold() -> float:
    return _load_bounded_float_env("FACE_MATCH_THRESHOLD", DEFAULT_FACE_MATCH_THRESHOLD)


def _load_passive_liveness_enforce() -> bool:
    raw = os.getenv("PASSIVE_LIVENESS_ENFORCE")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_passive_liveness_min_score() -> float:
    return _load_bounded_float_env("PASSIVE_LIVENESS_MIN_SCORE", DEFAULT_PASSIVE_LIVENESS_MIN_SCORE)


FACE_MATCH_THRESHOLD = _load_face_match_threshold()
PASSIVE_LIVENESS_ENFORCE = _load_passive_liveness_enforce()
PASSIVE_LIVENESS_MIN_SCORE = _load_passive_liveness_min_score()

# Whitelisted credential lockout schemas so SQL identifiers are never built from untrusted input.
_LOCKOUT_COLUMN_MAP = {
    "mpin": ("failed_mpin_attempts", "mpin_locked_until"),
    "security_answer": ("failed_answer_attempts", "answer_locked_until"),
    "face": ("failed_face_attempts", "face_locked_until"),
}


def _is_credential_locked(user, lock_field: str) -> tuple[bool, int]:
    """
    Returns (is_locked, seconds_remaining) for the given timestamp column name.
    Treats a missing or expired lock timestamp as unlocked.
    """
    locked_until_str = getattr(user, lock_field, None)
    if not user or not locked_until_str:
        return False, 0

    try:
        locked_until = datetime.datetime.fromisoformat(locked_until_str)
    except ValueError:
        return False, 0

    now = datetime.datetime.now() if locked_until.tzinfo is None else datetime.datetime.now(datetime.timezone.utc)
    remaining = (locked_until - now).total_seconds()
    if remaining <= 0:
        return False, 0
    return True, int(math.ceil(remaining))


def _register_credential_failure(
    session: Session,
    username: str,
    credential_key: str,
    max_failures: int,
    lock_minutes: int,
) -> int:
    """Atomically increments the whitelisted failure counter and locks when threshold is reached."""
    attempts_col, lock_col = _LOCKOUT_COLUMN_MAP[credential_key]
    uname = username.lower().strip()
    new_count = session.execute(
        text(f'UPDATE "user" SET {attempts_col} = {attempts_col} + 1 WHERE username = :u RETURNING {attempts_col}'),
        {"u": uname},
    ).scalar_one()

    if new_count >= max_failures:
        lock_until = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=lock_minutes)).isoformat()
        session.execute(
            text(f'UPDATE "user" SET {lock_col} = :lock_until, {attempts_col} = 0 WHERE username = :u'),
            {"lock_until": lock_until, "u": uname},
        )

    session.commit()
    session.expire_all()
    if new_count >= max_failures:
        from audit import record_audit_event
        record_audit_event(
            "lockout_started",
            username=uname,
            details={"lockout_type": credential_key},
        )
    return int(new_count)


def _reset_credential_failures(session: Session, username: str, credential_key: str) -> None:
    """Resets the whitelisted failure counter and clears its lock timestamp."""
    attempts_col, lock_col = _LOCKOUT_COLUMN_MAP[credential_key]
    uname = username.lower().strip()
    session.execute(
        text(f'UPDATE "user" SET {attempts_col} = 0, {lock_col} = NULL WHERE username = :u'),
        {"u": uname},
    )
    session.commit()
    session.expire_all()


def _check_credential_with_lockout(
    session: Session,
    user: UserTable,
    entered_val: str,
    credential_key: str,
    max_failures: int,
    lock_minutes: int,
    locked_prefix: str,
    mismatch_detail: str,
    on_success_callback=None,
) -> None:
    """Verifies a user credential with atomic failure counting and per-account lockout enforcement."""
    _, lock_col = _LOCKOUT_COLUMN_MAP[credential_key]
    locked, secs_remaining = _is_credential_locked(user, lock_col)
    if locked:
        mins_remaining = max(1, math.ceil(secs_remaining / 60))
        raise HTTPException(
            status_code=423,
            detail=f"{locked_prefix} Try again in {mins_remaining} minutes.",
        )

    stored_val = getattr(user, credential_key, None)
    if not stored_val or not verify_credential(entered_val, stored_val, on_success_callback=on_success_callback):
        new_failures = _register_credential_failure(session, user.username, credential_key, max_failures, lock_minutes)
        if new_failures >= max_failures:
            refreshed = session.exec(select(UserTable).where(UserTable.username == user.username)).first()
            _, secs_remaining = _is_credential_locked(refreshed, lock_col)
            mins_remaining = max(1, math.ceil(secs_remaining / 60))
            raise HTTPException(
                status_code=423,
                detail=f"{locked_prefix} Try again in {mins_remaining} minutes.",
            )
        raise HTTPException(status_code=400, detail=mismatch_detail)

    _reset_credential_failures(session, user.username, credential_key)


def is_mpin_locked(user) -> tuple[bool, int]:
    """
    Returns (is_locked, seconds_remaining).
    Treats a missing or expired mpin_locked_until timestamp as unlocked.
    """
    return _is_credential_locked(user, "mpin_locked_until")


def register_mpin_failure(session: Session, username: str) -> int:
    """
    Atomically increments failed_mpin_attempts in PostgreSQL/SQL.
    If new value >= MPIN_MAX_FAILURES, locks MPIN for MPIN_LOCK_MINUTES and resets counter to 0.
    Returns the new failure count that triggered this check.
    """
    return _register_credential_failure(session, username, "mpin", MPIN_MAX_FAILURES, MPIN_LOCK_MINUTES)


def reset_mpin_failures(session: Session, username: str) -> None:
    """Resets failed_mpin_attempts to 0 and clears mpin_locked_until."""
    _reset_credential_failures(session, username, "mpin")


def is_face_locked(user) -> tuple[bool, int]:
    """Returns (is_locked, seconds_remaining) for face login lockout."""
    return _is_credential_locked(user, "face_locked_until")


def register_face_failure(session: Session, username: str) -> int:
    """Atomically increments failed_face_attempts and locks face login when threshold is reached."""
    return _register_credential_failure(session, username, "face", FACE_MAX_FAILURES, FACE_LOCK_MINUTES)


def reset_face_failures(session: Session, username: str) -> None:
    """Resets failed_face_attempts to 0 and clears face_locked_until."""
    _reset_credential_failures(session, username, "face")


def check_mpin_with_lockout(
    session: Session,
    user: UserTable,
    entered_mpin: str,
    on_success_callback=None,
) -> None:
    """
    Verifies a user's MPIN with shared per-account lockout enforcement.
    Raises HTTPException(423) if locked or if this failure triggers a lock,
    or HTTPException(400, "Incorrect MPIN.") on mismatch.
    Resets the failure counter on success.
    """
    _check_credential_with_lockout(
        session=session,
        user=user,
        entered_val=entered_mpin,
        credential_key="mpin",
        max_failures=MPIN_MAX_FAILURES,
        lock_minutes=MPIN_LOCK_MINUTES,
        locked_prefix="Transfers are temporarily locked.",
        mismatch_detail="Incorrect MPIN.",
        on_success_callback=on_success_callback,
    )


def check_answer_with_lockout(
    session: Session,
    user: UserTable,
    entered_answer: str,
    on_success_callback=None,
) -> None:
    """
    Verifies a user's security answer with shared per-account lockout enforcement.
    Raises HTTPException(423) if locked or if this failure triggers a lock,
    or HTTPException(400, "Incorrect username or security answer.") on mismatch.
    Resets the failure counter on success.
    """
    _check_credential_with_lockout(
        session=session,
        user=user,
        entered_val=entered_answer,
        credential_key="security_answer",
        max_failures=ANSWER_MAX_FAILURES,
        lock_minutes=ANSWER_LOCK_MINUTES,
        locked_prefix="Too many attempts.",
        mismatch_detail="Incorrect username or security answer.",
        on_success_callback=on_success_callback,
    )


# JWT Configuration
JWT_SECRET = os.getenv("JWT_SECRET") or os.getenv("SECRET_KEY")
if not JWT_SECRET or JWT_SECRET in ["super-secret-key-for-bank-voice-ai", "your_jwt_secret_key_here"]:
    raise RuntimeError(
        "CRITICAL SECURITY ERROR: 'JWT_SECRET' (or 'SECRET_KEY') is not set or uses the insecure repository default! "
        "Please configure a strong, random JWT_SECRET in your .env file."
    )
JWT_ALGORITHM = "HS256"

def create_access_token(username: str, expires_delta_mins: int = 60) -> str:
    """
    Generates a secure, cryptographically signed JWT access token with unique jti and iat.
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    payload = {
        "sub": username.lower().strip(),
        "jti": secrets.token_urlsafe(16),
        "iat": now_utc,
        "exp": now_utc + datetime.timedelta(minutes=expires_delta_mins),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def extract_token_revocation_info(authorization: Optional[str]) -> tuple[Optional[str], int]:
    """Decode validated Bearer token to obtain (jti, remaining_ttl_seconds)."""
    if not authorization:
        return None, 0
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None, 0
    payload = jwt.decode(parts[1], JWT_SECRET, algorithms=[JWT_ALGORITHM])
    jti = payload.get("jti")
    exp = payload.get("exp")
    if not jti or not isinstance(jti, str):
        return None, 0
    remaining = max(1, math.ceil(float(exp) - time.time())) if exp is not None else 3600
    return jti, remaining


def get_current_user(authorization: Optional[str] = Header(None), session: Session = Depends(get_db_session)) -> str:
    """
    FastAPI dependency to extract and verify the JWT access token from the Authorization header.
    Rejects tokens missing a jti, revoked tokens, and fails closed if revocation storage errors.
    """
    if not authorization:
        logger.warning("Authentication failed: Missing Authorization header")
        raise HTTPException(status_code=401, detail="Missing authorization token.")

    try:
        # Expecting format "Bearer <token>"
        parts = authorization.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            logger.warning("Authentication failed: Invalid Authorization header format")
            raise HTTPException(status_code=401, detail="Invalid authorization header format. Use 'Bearer <token>'.")

        token = parts[1]
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        username = payload.get("sub")
        if not username:
            logger.warning("Authentication failed: Token payload is missing subject ('sub') claim")
            raise HTTPException(status_code=401, detail="Token payload is missing subject.")

        jti = payload.get("jti")
        if not jti or not isinstance(jti, str):
            logger.warning("Authentication failed: Token payload is missing 'jti' claim")
            raise HTTPException(status_code=401, detail="Invalid token. Please log in again.")

        try:
            revoked = get_state_store().is_revoked(jti)
        except Exception as exc:
            logger.error("Authentication failed closed during revocation check (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=401,
                detail="Session could not be verified. Please log in again.",
            )

        if revoked:
            logger.warning("Authentication failed: Token jti has been revoked for user '%s'", username)
            raise HTTPException(status_code=401, detail="Invalid token. Please log in again.")

        # Verify user still exists in the database
        user = session.exec(select(UserTable).where(UserTable.username == username)).first()
        if not user:
            logger.warning(f"Authentication failed: User '{username}' encoded in token does not exist in DB")
            raise HTTPException(status_code=401, detail="User in token does not exist.")

        return username
    except jwt.ExpiredSignatureError:
        logger.warning("Authentication failed: Token signature has expired")
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    except jwt.InvalidTokenError as e:
        logger.warning(f"Authentication failed: Invalid signature/token. Error: {e}")
        raise HTTPException(status_code=401, detail="Invalid token. Please log in again.")


