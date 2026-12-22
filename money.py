import re
from decimal import Decimal, InvalidOperation
from typing import Union

MoneyInput = Union[int, float, Decimal, str]

_CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)


def to_paise(
    value: MoneyInput,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> int:
    """
    Convert a rupee amount (int, str, Decimal, or float) to exact integer paise.

    Uses Decimal(str(value)) to avoid binary floating-point drift and rejects
    NaN/Inf, booleans, more than 2 decimal places, and (by default) <= 0 values.
    """
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid money amount: {value!r}")

    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    else:
        raw_str = str(value).strip()
        if not raw_str:
            raise ValueError("Money amount cannot be empty.")
        raw_str = _CURRENCY_PREFIX_RE.sub("", raw_str).replace(",", "").strip()
        if not raw_str:
            raise ValueError(f"Invalid money amount: {value!r}")
        try:
            dec = Decimal(raw_str)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid money amount: {value!r}") from exc

    if not dec.is_finite():
        raise ValueError(f"Money amount must be a finite number: {value!r}")

    scaled = dec * Decimal(100)
    if scaled != scaled.to_integral_value():
        raise ValueError(
            f"Money amount {value!r} has more than 2 decimal places; fractions of a paisa are not allowed."
        )

    paise = int(scaled.to_integral_value())

    if not allow_negative and paise < 0:
        raise ValueError("Money amount cannot be negative.")
    if not allow_zero and paise == 0:
        raise ValueError("Money amount must be greater than zero.")

    return paise


def paise_to_rupees_decimal(paise: int) -> Decimal:
    """Convert integer paise to an exact 2-decimal-place Decimal in rupees (for JSON/edge output)."""
    if not isinstance(paise, int) or isinstance(paise, bool):
        raise TypeError(f"paise must be an int, got {type(paise).__name__}")
    return (Decimal(paise) / Decimal(100)).quantize(Decimal("0.01"))


def _format_indian_digits(whole: int) -> str:
    s = str(whole)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return ",".join(reversed(groups)) + "," + last3


def paise_to_rupees_str(
    paise: int,
    *,
    symbol: str = "₹",
    grouping: bool = True,
    strip_whole_decimals: bool = False,
) -> str:
    """Format integer paise as a rupee string (e.g. '₹1,234.50') without floating-point math."""
    if not isinstance(paise, int) or isinstance(paise, bool):
        raise TypeError(f"paise must be an int, got {type(paise).__name__}")

    sign = "-" if paise < 0 else ""
    abs_paise = abs(paise)
    whole, frac = divmod(abs_paise, 100)
    whole_str = _format_indian_digits(whole) if grouping else str(whole)
    if strip_whole_decimals and frac == 0:
        return f"{sign}{symbol}{whole_str}"
    return f"{sign}{symbol}{whole_str}.{frac:02d}"
