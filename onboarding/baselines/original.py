"""The team's competition stages 1-2 (commit 493f17c), ported for offline scoring.

Stage 1 mirrors ``account_valid.py``: every leaf field path present in at least two of passport,
client_profile and account_form is compared pairwise after stripping non-alphanumeric ASCII and
lower-casing strings; ``None`` skips a comparison; list elements become indexed paths. Stage 2 mirrors
the MRZ cell of ``predict.ipynb``: passport number and birth date decoded from MRZ line 2 must equal
the profile values. Stage 3 (DeepSeek, needs an API credential) and stage 4 (random forest, the
``rf_model.pkl`` checkpoint is not in the repository) cannot run offline; clients that pass stages
1-2 are accepted.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..data import ClientRecord
from ..decision import Decision, Evidence, Method, Source

STAGE1_DOCS = ("passport", "client_profile", "account_form")


def _normalise(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return re.sub(r"[^a-zA-Z0-9]", "", value).lower()


def _leaves(data: Any, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, (dict, list)):
                yield from _leaves(value, path)
            else:
                yield path, value
    elif isinstance(data, list):
        for i, item in enumerate(data):
            yield from _leaves(item, f"{prefix}[{i}]")


def stage1_mismatches(record: ClientRecord) -> List[Evidence]:
    fields: Dict[str, Dict[str, Any]] = {}
    for doc in STAGE1_DOCS:
        data = record.doc(doc)
        if not data:
            continue
        for path, value in _leaves(data):
            fields.setdefault(path, {})[doc] = value
    found = []
    for path, by_doc in fields.items():
        docs = list(by_doc)
        for i in range(len(docs) - 1):
            for j in range(i + 1, len(docs)):
                a, b = by_doc[docs[i]], by_doc[docs[j]]
                if a is None or b is None:
                    continue
                if _normalise(a) != _normalise(b):
                    found.append(
                        Evidence(
                            check="stage1_cross_document_field",
                            outcome="contradiction",
                            comparison="equality after removing non-alphanumeric ASCII and lower-casing",
                            sources=[
                                Source(docs[i], path, a, _normalise(a)),
                                Source(docs[j], path, b, _normalise(b)),
                            ],
                        )
                    )
    return found


def decode_mrz_line2(line2: str) -> Tuple[str, str]:
    data = line2.replace("<", "")
    number = data[:9]
    digits = data[12:]
    birth = digits[:2] + "-" + digits[2:4] + "-" + digits[4:]
    birth = ("20" if int(digits[:2]) <= 10 else "19") + birth
    return number, birth


def stage2_mrz(record: ClientRecord) -> Optional[Evidence]:
    mrz = record.passport.get("passport_mrz")
    profile = record.client_profile
    try:
        number, birth = decode_mrz_line2(mrz[1])
    except (TypeError, IndexError, ValueError) as exc:
        return Evidence(
            check="stage2_mrz",
            outcome="error",
            comparison="MRZ line 2 decoding",
            sources=[Source("passport", "passport_mrz", mrz)],
            detail=f"the competition notebook would raise {type(exc).__name__} here",
        )
    if number != profile.get("passport_number") or birth != profile.get("birth_date"):
        return Evidence(
            check="stage2_mrz",
            outcome="contradiction",
            comparison="MRZ-decoded passport number and birth date equal profile values",
            sources=[
                Source("passport", "passport_mrz[1]", mrz[1], {"passport_number": number, "birth_date": birth}),
                Source(
                    "client_profile",
                    "passport_number,birth_date",
                    {"passport_number": profile.get("passport_number"), "birth_date": profile.get("birth_date")},
                ),
            ],
        )
    return None


class OriginalBaseline(Method):
    name = "original_stages_1_2"
    description = "Team submission stages 1-2: cross-document field equality, then MRZ check; otherwise Accept."

    def decide(self, record: ClientRecord) -> Decision:
        mismatches = stage1_mismatches(record)
        if mismatches:
            return Decision("Reject", "reject", "stage1_cross_document_field", mismatches)
        mrz = stage2_mrz(record)
        if mrz is not None:
            return Decision("Reject", "reject", "stage2_mrz", [mrz])
        return Decision("Accept", "default", "passed_stages_1_2")
