"""Typed normalisation used by every comparison (text identities, amounts, years, dates)."""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

AMOUNT_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^\d+(?:\.\d+)?$")


def norm_text(value: Any) -> str:
    """Identity form for names and institutions: NFKC, case-folded, single spaces, no edge punctuation."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip().strip(".,;:").strip()
    return text.casefold()


def fold(value: Any) -> str:
    """Looser form: accents removed and punctuation dropped, for flagging near-identical spellings."""
    text = unicodedata.normalize("NFKD", norm_text(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^0-9a-z]+", "", text)


def parse_amount(token: Any) -> Optional[Decimal]:
    if token is None:
        return None
    text = str(token).strip()
    if not AMOUNT_RE.match(text):
        return None
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def amounts_equal(narrative: Optional[Decimal], profile: Any) -> bool:
    if narrative is None or not isinstance(profile, (int, float)) or isinstance(profile, bool):
        return False
    return narrative == Decimal(str(profile))


def parse_year(token: Any) -> Optional[int]:
    if isinstance(token, int) and not isinstance(token, bool):
        return token
    if isinstance(token, str) and re.fullmatch(r"\d{4}", token.strip()):
        return int(token)
    return None


def parse_date(value: Any) -> Optional[date]:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def age_on(birth: date, reference: date) -> int:
    return reference.year - birth.year - ((reference.month, reference.day) < (birth.month, birth.day))
