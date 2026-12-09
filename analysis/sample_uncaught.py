"""E2 sample: train clients that pass every structured baseline rule, by label, for manual reading.

Question: what separates Rejects that the structured rules miss from Accepts? Reads train split only.
Writes artifacts/analysis/uncaught_sample.txt (local harness file; contains client documents).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.baselines.original import OriginalBaseline  # noqa: E402
from onboarding.baselines.reference_rules import ReferenceRuleSubset  # noqa: E402
from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import REPO_ROOT, load_labelled_dataset  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def main(per_label: int = 8, seed: int = 7) -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    ref, orig = ReferenceRuleSubset(), OriginalBaseline()
    uncaught = [c for c in train if ref.decide(ds.records[c]).label == "Accept" and orig.decide(ds.records[c]).label == "Accept"]
    rng = random.Random(seed)
    out = []
    for label in ("Reject", "Accept"):
        pool = [c for c in uncaught if ds.labels[c] == label]
        out.append(f"===== {label}: {len(pool)} uncaught train clients; showing {per_label} =====")
        for cid in rng.sample(pool, per_label):
            rec = ds.records[cid]
            out.append(f"\n----- {cid} [{label}] -----")
            out.append("PROFILE: " + json.dumps(rec.client_profile, ensure_ascii=False))
            out.append("PASSPORT: " + json.dumps({k: v for k, v in rec.passport.items() if k != "passport_mrz"}, ensure_ascii=False))
            for section, text in rec.client_description.items():
                out.append(f"[{section}] {text.strip()}")
    path = REPO_ROOT / "artifacts" / "analysis" / "uncaught_sample.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"uncaught train clients: {len(uncaught)} ({sum(ds.labels[c] == 'Reject' for c in uncaught)} Reject)")


if __name__ == "__main__":
    main()
