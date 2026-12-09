"""Mask direct identifiers in a decision before it leaves the evaluation harness."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .data import ClientRecord


def _identifiers(record: ClientRecord) -> List[Tuple[str, str]]:
    p, cp, af = record.passport, record.client_profile, record.account_form
    found: List[Tuple[str, str]] = []

    def add(value: Any, tag: str) -> None:
        if isinstance(value, list):
            for v in value:
                add(v, tag)
        elif isinstance(value, (str, int)) and str(value).strip() and len(str(value).strip()) >= 2:
            found.append((str(value).strip(), tag))

    for doc in (p, af):
        for key in ("first_name", "middle_name", "last_name"):
            add(doc.get(key), "<NAME>")
    for doc in (cp, af):
        add(doc.get("name"), "<NAME>")
        add(doc.get("email_address"), "<EMAIL>")
        add(doc.get("phone_number"), "<PHONE>")
        address = doc.get("address") or {}
        add(address.get("street name"), "<STREET>")
        add(address.get("postal code"), "<POSTCODE>")
    for doc in (p, cp, af):
        add(doc.get("passport_number"), "<PASSPORT_NO>")
    for line in p.get("passport_mrz") or []:
        add(line, "<MRZ_LINE>")
    found.sort(key=lambda item: -len(item[0]))
    return found


def _mask(text: str, identifiers: List[Tuple[str, str]]) -> str:
    for value, tag in identifiers:
        text = re.sub(re.escape(value), tag, text, flags=re.IGNORECASE)
    return text


def redact_decision(decision: Dict, record: ClientRecord) -> Dict:
    identifiers = _identifiers(record)

    def walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        if isinstance(obj, str):
            return _mask(obj, identifiers)
        return obj

    return walk(decision)
