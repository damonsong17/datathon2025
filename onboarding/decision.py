"""Decision and evidence records shared by every method."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .data import ClientRecord

OUTCOMES = ("contradiction", "invalid", "absent", "ambiguous", "consistent", "error")


@dataclass
class Source:
    doc: str
    field: str
    value: Any = None
    normalised: Any = None
    span: Optional[List[int]] = None

    def as_dict(self) -> Dict:
        return {k: v for k, v in asdict(self).items() if v is not None or k in ("doc", "field")}


@dataclass
class Evidence:
    check: str
    outcome: str
    comparison: str
    sources: List[Source] = field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> Dict:
        return {
            "check": self.check,
            "outcome": self.outcome,
            "comparison": self.comparison,
            "sources": [s.as_dict() for s in self.sources],
            "detail": self.detail,
        }


@dataclass
class Decision:
    label: str
    status: str
    decided_by: str
    evidence: List[Evidence] = field(default_factory=list)
    score: Optional[float] = None

    @property
    def covered(self) -> bool:
        return self.status in ("reject", "accept")

    def as_dict(self) -> Dict:
        return {
            "label": self.label,
            "status": self.status,
            "decided_by": self.decided_by,
            "score": self.score,
            "evidence": [e.as_dict() for e in self.evidence],
        }


class Method:
    name = "method"
    description = ""
    needs_fit = False

    def fit(self, records: Dict[str, ClientRecord], labels: Dict[str, str]) -> "Method":
        return self

    def decide(self, record: ClientRecord) -> Decision:
        raise NotImplementedError
