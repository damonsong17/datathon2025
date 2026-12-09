"""Parity checks for the ported baselines (whole-archive diagnostics, as in the preliminary audit)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict

from .baselines.original import OriginalBaseline, stage1_mismatches
from .baselines.reference_rules import RUNNABLE_RULES, UNAVAILABLE_RULES, ReferenceRuleSubset
from .data import REPO_ROOT, Dataset

AUDIT = {
    "original_stages_1_2": {"rejects_caught": 2565, "accepts_rejected": 0},
    "reference_rules_17": {"rejects_caught": 4005, "accepts_rejected": 0},
    "rejects_total": 4992,
    "accepts_total": 5008,
}


def team_stage1_file_parity(dataset: Dataset, path: Path = REPO_ROOT / "validation_results.csv") -> Dict:
    """Compare ported stage 1 with the team's own account_valid.py output on the 10,000 clients."""
    if not path.is_file():
        return {"available": False}
    with open(path, newline="", encoding="utf-8") as handle:
        team = {row["client_id"]: row["valid"] == "True" for row in csv.DictReader(handle)}
    ported = {cid: not stage1_mismatches(rec) for cid, rec in dataset.records.items()}
    common = set(team) & set(ported)
    disagreements = sum(1 for cid in common if team[cid] != ported[cid])
    return {
        "available": True,
        "team_file_rows": len(team),
        "clients_compared": len(common),
        "team_valid": sum(team[c] for c in common),
        "ported_valid": sum(ported[c] for c in common),
        "disagreements": disagreements,
    }


def whole_archive_counts(dataset: Dataset) -> Dict:
    out = {}
    for method in (OriginalBaseline(), ReferenceRuleSubset()):
        caught = rejected_accepts = errors = 0
        first_rule = Counter()
        for cid, record in dataset.records.items():
            decision = method.decide(record)
            errors += sum(1 for e in decision.evidence if e.outcome == "error")
            if decision.label == "Reject":
                first_rule[decision.decided_by] += 1
                if dataset.labels[cid] == "Reject":
                    caught += 1
                else:
                    rejected_accepts += 1
        audit = AUDIT[method.name]
        out[method.name] = {
            "rejects_caught": caught,
            "accepts_rejected": rejected_accepts,
            "evidence_errors": errors,
            "first_firing_check_counts": dict(first_rule.most_common()),
            "audit_rejects_caught": audit["rejects_caught"],
            "audit_accepts_rejected": audit["accepts_rejected"],
            "matches_audit": caught == audit["rejects_caught"] and rejected_accepts == audit["accepts_rejected"],
        }
    out["reference_rules_17"]["runnable_rules_in_order"] = RUNNABLE_RULES
    out["reference_rules_17"]["unavailable_rules"] = UNAVAILABLE_RULES
    out["totals"] = {
        "rejects": sum(1 for v in dataset.labels.values() if v == "Reject"),
        "accepts": sum(1 for v in dataset.labels.values() if v == "Accept"),
    }
    return out
