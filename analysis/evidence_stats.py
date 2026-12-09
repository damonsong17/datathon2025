"""E8 evidence statistics: for every check family and outcome, how many train clients of each label carry it.

Question (both directions of the inconsistency hypothesis): how often do Accepts contain a
discrepancy, and how often do Rejects contain none? Fits the candidate on train only and writes
results/evidence_stats_train.json (aggregate counts, no client identifiers).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST, RESULTS  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier, family  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    clf = EvidenceClassifier().fit({c: ds.records[c] for c in train}, {c: ds.labels[c] for c in train})
    print("fitted:", json.dumps(clf.fitted.as_dict())[:600])
    rows = []
    any_flag = Counter()
    any_contra = Counter()
    for cid in train:
        items = clf.evidence(ds.records[cid])
        label = ds.labels[cid]
        any_flag[(label, any(e.outcome in NON_CONSISTENT for e in items))] += 1
        any_contra[(label, any(e.outcome in ("contradiction", "invalid") for e in items))] += 1
    for key, counts in clf.family_stats.items():
        fam, outcome = key.rsplit("|", 1)
        rows.append({"family": fam, "outcome": outcome, "Accept": counts.get("Accept", 0), "Reject": counts.get("Reject", 0)})
    rows.sort(key=lambda r: (-r["Accept"], -r["Reject"]))
    print("\nclients with any non-consistent evidence:", dict(any_flag))
    print("clients with any contradiction/invalid:", dict(any_contra))
    print(f"\n{'family':45s} {'outcome':13s} {'Accept':>7s} {'Reject':>7s}")
    for r in rows:
        print(f"{r['family']:45s} {r['outcome']:13s} {r['Accept']:7d} {r['Reject']:7d}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evidence_stats_train.json").write_text(
        json.dumps({"clients_with_any_flag": {f"{k[0]}|{k[1]}": v for k, v in any_flag.items()},
                    "clients_with_contradiction_or_invalid": {f"{k[0]}|{k[1]}": v for k, v in any_contra.items()},
                    "families": rows, "reject_families": sorted(clf.reject_families),
                    "review_reject_families": sorted(clf.review_reject_families)}, indent=1) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
