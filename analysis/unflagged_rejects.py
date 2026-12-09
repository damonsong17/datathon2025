"""E9 unflagged Rejects: train Rejects for which no check returns a non-consistent outcome.

Question: what discrepancy types do the current checks not cover? Writes a local reading file
artifacts/analysis/unflagged_rejects.txt with full documents (train split only) and prints counts.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import REPO_ROOT, load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def main(n: int = 12) -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    clf = EvidenceClassifier().fit({c: ds.records[c] for c in train}, {c: ds.labels[c] for c in train})
    pool = []
    for cid in train:
        if ds.labels[cid] != "Reject":
            continue
        flags = [e for e in clf.evidence(ds.records[cid]) if e.outcome in NON_CONSISTENT and e.check != "internal.passport_expired"]
        if not flags:
            pool.append(cid)
    print("unflagged train Rejects:", len(pool))
    out = []
    for cid in random.Random(11).sample(pool, min(n, len(pool))):
        rec = ds.records[cid]
        out.append(f"\n===== {cid} =====")
        for doc in ("passport", "account_form", "client_profile"):
            out.append(f"{doc.upper()}: " + json.dumps(rec.doc(doc), ensure_ascii=False))
        for section, text in rec.client_description.items():
            out.append(f"[{section}] {text.strip()}")
    path = REPO_ROOT / "artifacts" / "analysis" / "unflagged_rejects.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
