"""E12 categorical combinations: do unflagged Rejects use profile category pairs that no train Accept uses?"""

from __future__ import annotations

import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402

KEYS = ["investment_risk_profile", "investment_experience", "investment_horizon", "type_of_mandate", "marital_status", "currency"]


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    clf = EvidenceClassifier().fit({c: ds.records[c] for c in train}, {c: ds.labels[c] for c in train})
    groups = defaultdict(list)
    for cid in train:
        groups[ds.labels[cid]].append(cid)
        if ds.labels[cid] == "Reject":
            if not [e for e in clf.evidence(ds.records[cid]) if e.outcome in NON_CONSISTENT and e.check != "internal.passport_expired"]:
                groups["unflagged"].append(cid)
    for a, b in itertools.combinations(KEYS, 2):
        accepted = Counter((ds.records[c].client_profile.get(a), ds.records[c].client_profile.get(b)) for c in groups["Accept"])

        def unseen(ids):
            return sum(1 for c in ids if accepted[(ds.records[c].client_profile.get(a), ds.records[c].client_profile.get(b))] == 0)

        print(f"{a:24s} x {b:24s} unseen among Accepts: unflagged={unseen(groups['unflagged'])}/{len(groups['unflagged'])} all Rejects={unseen(groups['Reject'])}")


if __name__ == "__main__":
    main()
