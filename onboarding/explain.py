"""Plain-text rendering of a decision and its evidence for reviewers."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

OUTCOME_LABEL = {
    "contradiction": "CONTRADICTION",
    "invalid": "INVALID VALUE",
    "absent": "ABSENT",
    "ambiguous": "AMBIGUOUS",
    "error": "ERROR",
    "consistent": "consistent",
}


def _value(source: Dict) -> str:
    text = f"{source.get('value')!r}"
    if "normalised" in source and source.get("normalised") not in (None, source.get("value")):
        text += f" -> {source['normalised']!r}"
    if source.get("span"):
        text += f" [chars {source['span'][0]}-{source['span'][1]}]"
    return text


def render(decision: Dict, client: str = "", max_items: int = 12) -> str:
    lines: List[str] = []
    head = f"{client}: " if client else ""
    lines.append(f"{head}{decision['label']} (status: {decision['status']}; decided by: {decision['decided_by']})")
    evidence = decision.get("evidence", [])
    flagged = [e for e in evidence if e["outcome"] != "consistent"]
    for e in flagged[:max_items]:
        lines.append(f"  - {OUTCOME_LABEL.get(e['outcome'], e['outcome'])}: {e['check']}  ({e['comparison']})")
        for s in e.get("sources", []):
            lines.append(f"      {s['doc']}.{s['field']}: {_value(s)}")
        if e.get("detail"):
            lines.append(f"      text: {e['detail'][:220]}")
    if len(flagged) > max_items:
        lines.append(f"  ... {len(flagged) - max_items} more flagged items")
    if not flagged:
        for e in evidence:
            lines.append(f"  - {e['comparison']}")
            if e.get("detail"):
                counts = Counter(part.split("=")[0].split(".")[0] for part in e["detail"].split(", "))
                lines.append(f"      distinct checks by area: {dict(counts)}")
    return "\n".join(lines)
