"""
NIST SP 800-63B-inspired password & MPIN strength policy helpers.

Security rules enforced by this module:
- Never log, store, or include rejected passwords/MPINs (or SHA-1 suffixes) in exceptions, logs, or audit rows.
- Passwords are NFKC-normalised before validation and hashing; spaces and Unicode passphrases are allowed.
- Optional Have I Been Pwned range check uses k-anonymity (5-char SHA-1 prefix only, 2s timeout, fail-open with one warning).
"""

import hashlib
import logging
import os
from pathlib import Path
import re
from typing import Optional
import unicodedata

import httpx

from translations import get_translated_message

_logger = logging.getLogger("bankvoiceai.security")

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
HIBP_RANGE_URL = "https://api.pwnedpasswords.com/range/{prefix}"
HIBP_TIMEOUT_SECONDS = 2.0
COMMON_PASSWORDS_PATH = Path(__file__).resolve().parent / "data" / "security" / "common_passwords.txt"

_FORBIDDEN_CONTEXT_WORDS = ("nidhivani", "bank", "password")

_KEYBOARD_AND_ALPHA_SEQUENCES = (
    "01234567890",
    "09876543210",
    "abcdefghijklmnopqrstuvwxyz",
    "zyxwvutsrqponmlkjihgfedcba",
    "qwertyuiopasdfghjklzxcvbnm",
    "mnbvcxzlkjhgfdsapoiuytrewq",
    "qwertyuiop",
    "poiuytrewq",
    "asdfghjkl",
    "lkjhgfdsa",
    "zxcvbnm",
    "mnbvcxz",
)

# Common 4-digit PINs rejected alongside all-same and straight sequences:
# keypad diagonals/columns (2580, 0852), repeating pairs (1212, 1313, 1122, 2211, 4455, 6969, 1010, 0101),
# common years/PINs (1984, 1990, 1995, 1998, 1999, 2000, 2001, 2020, 2024, 2025, 2026),
# wrap-around sequences (7890, 0987), and cliché codes (1004, 1337, 1230).
COMMON_MPINS: frozenset[str] = frozenset({
    "1212", "1313", "1122", "2211", "4455", "6969", "2580", "0852",
    "1004", "2000", "2001", "1984", "1990", "1995", "1998", "1999",
    "2020", "2024", "2025", "2026", "1010", "0101", "1230", "1337",
    "7890", "0987", "2468", "8642",
})


class PasswordPolicyError(ValueError):
    """Raised when a candidate password or MPIN violates policy."""

    def __init__(self, key: str, message: str):
        super().__init__(message)
        self.key = key
        self.message = message


def _load_common_passwords() -> frozenset[str]:
    if not COMMON_PASSWORDS_PATH.exists():
        _logger.warning("Common passwords file not found at %s", COMMON_PASSWORDS_PATH)
        return frozenset()
    items: set[str] = set()
    with COMMON_PASSWORDS_PATH.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            low = raw.lower()
            items.add(low)
            items.add(unicodedata.normalize("NFKC", low))
    return frozenset(items)


COMMON_PASSWORDS: frozenset[str] = _load_common_passwords()


def normalize_password(password: Optional[str]) -> str:
    """Apply Unicode NFKC normalisation without stripping internal spaces or enforcing character classes."""
    if not password:
        return ""
    return unicodedata.normalize("NFKC", password)


def _get_breach_check_mode() -> str:
    raw = os.getenv("PASSWORD_BREACH_CHECK", "off")
    mode = (raw or "off").strip().lower()
    if mode in ("off", "hibp"):
        return mode
    _logger.warning("Invalid PASSWORD_BREACH_CHECK=%r (expected off|hibp); defaulting to off", raw)
    return "off"


def _fetch_hibp_range(prefix: str) -> str:
    resp = httpx.get(
        HIBP_RANGE_URL.format(prefix=prefix),
        timeout=HIBP_TIMEOUT_SECONDS,
        headers={
            "Add-Padding": "true",
            "User-Agent": "NidhiVaniAI-PasswordPolicy",
        },
    )
    resp.raise_for_status()
    return resp.text


def _is_password_breached_hibp(normalized_password: str) -> bool:
    digest = hashlib.sha1(normalized_password.encode("utf-8")).hexdigest().upper()
    prefix, suffix = digest[:5], digest[5:]
    try:
        body = _fetch_hibp_range(prefix)
    except Exception as exc:
        _logger.warning(
            "HIBP breach check unreachable (%s); allowing password without breach check",
            type(exc).__name__,
        )
        return False

    for line in body.splitlines():
        part_suffix, _, count_str = line.partition(":")
        if part_suffix.strip().upper() == suffix:
            try:
                if int(count_str.strip()) > 0:
                    return True
            except ValueError:
                return True
    return False


def _is_simple_repeat_or_sequence(lowered: str) -> bool:
    compact = lowered.strip()
    if not compact:
        return True
    if len(set(compact)) <= 1:
        return True
    # Periodic short repeats such as "abababab" or "12312312"
    for unit_len in (2, 3):
        if len(compact) >= unit_len * 3:
            unit = compact[:unit_len]
            if (unit * ((len(compact) // unit_len) + 1))[:len(compact)] == compact:
                return True
    # Full string (or 8+ char monotonic/keyboard sequence)
    for seq in _KEYBOARD_AND_ALPHA_SEQUENCES:
        if compact in seq:
            return True
    if len(compact) >= 6:
        diffs = {ord(compact[i + 1]) - ord(compact[i]) for i in range(len(compact) - 1)}
        if diffs in ({1}, {-1}, {0}):
            return True
    return False


def validate_password(
    raw_password: Optional[str],
    *,
    username: Optional[str] = None,
    display_name: Optional[str] = None,
    language: str = "en-in",
) -> str:
    """
    Validate candidate password according to NIST SP 800-63B guidance.
    Returns the NFKC-normalised password when valid, or raises PasswordPolicyError with a friendly message.
    """
    norm = normalize_password(raw_password)
    if len(norm) < MIN_PASSWORD_LENGTH or not norm.strip():
        raise PasswordPolicyError("pw_too_short", get_translated_message("pw_too_short", language))
    if len(norm) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError("pw_too_long", get_translated_message("pw_too_long", language))

    lowered = norm.lower()

    if _is_simple_repeat_or_sequence(lowered):
        raise PasswordPolicyError("pw_simple_pattern", get_translated_message("pw_simple_pattern", language))

    if lowered in COMMON_PASSWORDS or lowered.strip() in COMMON_PASSWORDS:
        raise PasswordPolicyError("pw_too_common", get_translated_message("pw_too_common", language))

    # Context-specific identity checks (username & any 3+ letter part of display name)
    uname_clean = normalize_password((username or "").strip()).lower()
    if len(uname_clean) >= 2 and uname_clean in lowered:
        raise PasswordPolicyError("pw_contains_identity", get_translated_message("pw_contains_identity", language))

    name_norm = normalize_password(display_name or "")
    for part in re.findall(r"[^\W\d_]+", name_norm, re.UNICODE):
        if len(part) >= 3 and part.lower() in lowered:
            raise PasswordPolicyError("pw_contains_identity", get_translated_message("pw_contains_identity", language))

    for word in _FORBIDDEN_CONTEXT_WORDS:
        if word in lowered:
            raise PasswordPolicyError("pw_contains_context", get_translated_message("pw_contains_context", language))

    if _get_breach_check_mode() == "hibp" and _is_password_breached_hibp(norm):
        raise PasswordPolicyError("pw_breached", get_translated_message("pw_breached", language))

    return norm


def validate_mpin(raw_mpin: Optional[str], *, language: str = "en-in") -> str:
    """
    Validate a 4-digit MPIN on creation/reset:
    rejects non-4-digit values, all-same digits (0000..9999), ascending/descending sequences,
    and the documented COMMON_MPINS list.
    """
    mpin = normalize_password((raw_mpin or "").strip())
    if not re.fullmatch(r"\d{4}", mpin):
        raise PasswordPolicyError("mpin_invalid_format", get_translated_message("mpin_invalid_format", language))

    if len(set(mpin)) == 1:
        raise PasswordPolicyError("mpin_too_weak", get_translated_message("mpin_too_weak", language))

    diffs = [int(mpin[i + 1]) - int(mpin[i]) for i in range(3)]
    if diffs == [1, 1, 1] or diffs == [-1, -1, -1]:
        raise PasswordPolicyError("mpin_too_weak", get_translated_message("mpin_too_weak", language))

    if mpin in COMMON_MPINS:
        raise PasswordPolicyError("mpin_too_weak", get_translated_message("mpin_too_weak", language))

    return mpin
