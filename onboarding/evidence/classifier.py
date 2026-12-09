"""Evidence classifier and the variants used for ablations.

Decision rule: every check produces evidence with an outcome. A client is rejected when it has at
least one contradiction or invalid value from a check family that the training split marks as
reliable (Reject share at least ``min_precision``). Clients without such evidence but with absent or
ambiguous evidence, or with contradictions from unreliable families, are review cases and are mapped
to ``review_label`` before challenge scoring. Clients whose evidence is all consistent are accepted.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..baselines.reference_rules import evaluate_rules
from ..data import ClientRecord
from ..decision import Decision, Evidence, Method
from .checks import Fitted, collect_evidence, fit_conventions

NON_CONSISTENT = ("contradiction", "invalid", "absent", "ambiguous", "error")
OUTCOME_ORDER = {"contradiction": 0, "invalid": 1, "absent": 2, "ambiguous": 3, "error": 4, "consistent": 5}


def family(check: str) -> str:
    parts = check.split(".")
    if parts[0] in ("complete", "vocabulary", "lookup"):
        return ".".join(parts[:2])
    if check.startswith("identity.mrz") or check.startswith("internal.chronology"):
        return ".".join(parts[:2])
    return check


class EvidenceClassifier(Method):
    needs_fit = True

    def __init__(
        self,
        name: str = "candidate",
        description: str = "",
        structured: bool = True,
        narrative: bool = True,
        reject_outcomes: Sequence[str] = ("contradiction", "invalid"),
        review_rejects: Sequence[str] = ("absent",),
        min_precision: float = 0.99,
        min_support: int = 3,
        review_label: str = "Accept",
        learned_filter: bool = True,
        prefilter_reference: bool = False,
        exclude_prefixes: Sequence[str] = (),
    ) -> None:
        self.name = name
        self.description = description or "Evidence classifier"
        self.structured = structured
        self.narrative = narrative
        self.reject_outcomes = tuple(reject_outcomes)
        self.review_rejects = tuple(review_rejects)
        self.min_precision = min_precision
        self.min_support = min_support
        self.review_label = review_label
        self.learned_filter = learned_filter
        self.prefilter_reference = prefilter_reference
        self.exclude_prefixes = tuple(exclude_prefixes)
        self.fitted = Fitted()
        self.family_stats: Dict[str, Dict[str, int]] = {}
        self.reject_families: set = set()
        self.review_reject_families: set = set()

    def config(self) -> Dict:
        return {
            "structured": self.structured,
            "narrative": self.narrative,
            "reject_outcomes": list(self.reject_outcomes),
            "review_rejects": list(self.review_rejects),
            "min_precision": self.min_precision,
            "min_support": self.min_support,
            "review_label": self.review_label,
            "learned_filter": self.learned_filter,
            "prefilter_reference": self.prefilter_reference,
            "exclude_prefixes": list(self.exclude_prefixes),
            "fitted": self.fitted.as_dict(),
            "reject_families": sorted(self.reject_families),
            "review_reject_families": sorted(self.review_reject_families),
        }

    def evidence(self, record: ClientRecord) -> List[Evidence]:
        items = collect_evidence(record, self.fitted, self.structured, self.narrative)
        if self.exclude_prefixes:
            items = [e for e in items if not e.check.startswith(self.exclude_prefixes)]
        return items

    def fit(self, records: Dict[str, ClientRecord], labels: Dict[str, str]) -> "EvidenceClassifier":
        self.fitted = fit_conventions(records, labels)
        stats: Dict[str, Counter] = {}
        for cid, record in records.items():
            try:
                items = self.evidence(record)
            except Exception:
                continue
            seen = {(family(e.check), e.outcome) for e in items if e.outcome in NON_CONSISTENT}
            for fam, outcome in seen:
                stats.setdefault(f"{fam}|{outcome}", Counter())[labels[cid]] += 1
        self.family_stats = {k: dict(v) for k, v in sorted(stats.items())}
        reject_keys, review_keys = set(), set()
        for key, counts in stats.items():
            fam, outcome = key.rsplit("|", 1)
            total = counts["Accept"] + counts["Reject"]
            precise = total >= self.min_support and counts["Reject"] / total >= self.min_precision
            if outcome in self.reject_outcomes and (precise or not self.learned_filter):
                reject_keys.add(key)
            elif outcome in self.review_rejects and precise:
                review_keys.add(key)
        self.reject_families = reject_keys
        self.review_reject_families = review_keys
        return self

    def decide(self, record: ClientRecord) -> Decision:
        if self.prefilter_reference:
            fired = evaluate_rules(record)
            if fired:
                return Decision("Reject", "reject", fired[0].check, fired)
        try:
            items = self.evidence(record)
        except Exception as exc:
            failure = Evidence(check="evidence_error", outcome="error", comparison="evidence collection failed", detail=f"{type(exc).__name__}: {exc}")
            return Decision(self.review_label, "review", "review:evidence_error", [failure])
        items.sort(key=lambda e: OUTCOME_ORDER.get(e.outcome, 9))
        flagged = [e for e in items if e.outcome in NON_CONSISTENT]
        decisive = [e for e in flagged if f"{family(e.check)}|{e.outcome}" in self.reject_families]
        if decisive:
            return Decision("Reject", "reject", decisive[0].check, decisive + [e for e in flagged if e not in decisive])
        review_reject = [e for e in flagged if f"{family(e.check)}|{e.outcome}" in self.review_reject_families]
        if review_reject:
            return Decision("Reject", "reject", review_reject[0].check, review_reject + [e for e in flagged if e not in review_reject])
        if flagged:
            return Decision(self.review_label, "review", f"review:{flagged[0].check}", flagged)
        consistent = Counter(e.check for e in items)
        summary = Evidence(
            check="all_checks",
            outcome="consistent",
            comparison=f"{len(items)} comparisons, none contradicted, absent or ambiguous",
            detail=", ".join(f"{k}={v}" for k, v in sorted(consistent.items())),
        )
        return Decision("Accept", "accept", "all_checks_consistent", [summary])


def _make(**kwargs) -> Callable[[], EvidenceClassifier]:
    return lambda: EvidenceClassifier(**kwargs)


CANDIDATE_FACTORIES: Dict[str, Callable[[], Method]] = {
    "candidate": _make(
        name="candidate",
        description="Evidence classifier: typed structured checks plus span-grounded narrative checks; reject on "
        "contradiction/invalid evidence from check families with training Reject share >= 0.99; review cases -> Accept.",
    ),
}

ABLATION_FACTORIES: Dict[str, Callable[[], Method]] = {
    "ablate_structured_only": _make(name="ablate_structured_only", description="Candidate with structured checks only.", narrative=False),
    "ablate_narrative_only": _make(name="ablate_narrative_only", description="Candidate with narrative checks only.", structured=False),
    "ablate_no_filter": _make(name="ablate_no_filter", description="Candidate rejecting on every contradiction/invalid item (no training filter).", learned_filter=False),
    "ablate_no_lookups": _make(name="ablate_no_lookups", description="Candidate without the lookups learned from training Accepts.", exclude_prefixes=("lookup.",)),
    "ablate_no_plausibility": _make(name="ablate_no_plausibility", description="Candidate without plausibility checks (zero salary, savings ratio, passport validity length).", exclude_prefixes=("plausibility.", "lookup.passport_validity")),
    "ablate_absent_review": _make(name="ablate_absent_review", description="Candidate where absent evidence never rejects (always review -> Accept).", review_rejects=()),
    "ablate_review_reject": _make(name="ablate_review_reject", description="Candidate mapping review cases to Reject.", review_label="Reject"),
    "cascade_reference_then_narrative": _make(
        name="cascade_reference_then_narrative",
        description="Reference 17-rule subset first, then the candidate's narrative checks only.",
        structured=False,
        prefilter_reference=True,
    ),
}
