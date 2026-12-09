"""E14 residual cues: last sweep for signals in Rejects that no check flags (train split only).

Cues: RM meeting city versus domicile (pairs seen among train Accepts), e-mail top-level domain and
phone prefix versus domicile, domicile among preferred markets, and life-stage wording of the
client summary versus employment status.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier  # noqa: E402
from onboarding.evidence.narrative import parse_description  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402

YOUNG = re.compile(r"starting a career|embarks on (?:his|her) professional journey|building a successful career")


def cues(rec) -> dict:
    cp = rec.client_profile
    parsed = parse_description(rec.client_description)
    city = next((f.slots.get("city") for f in parsed.of("rm") if f.slots.get("city")), None)
    email = str(cp.get("email_address") or "")
    phone = str(cp.get("phone_number") or "")
    jobs = cp.get("employment_history") or []
    summary = rec.client_description.get("Client Summary", "")
    return {
        "city_domicile": (city, cp.get("country_of_domicile")),
        "tld_domicile": (email.rsplit(".", 1)[-1] if "." in email else "", cp.get("country_of_domicile")),
        "prefix_domicile": (phone.split(" ")[0] if phone.startswith("+") else "local", cp.get("country_of_domicile")),
        "domicile_in_markets": cp.get("country_of_domicile") in (cp.get("preferred_markets") or []),
        "young_summary_with_career": bool(YOUNG.search(summary)) and bool(jobs),
    }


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
    feats = {c: cues(ds.records[c]) for c in train}
    for name in ("city_domicile", "tld_domicile", "prefix_domicile"):
        seen = Counter(feats[c][name] for c in groups["Accept"])
        print(f"{name:28s} unseen among Accepts: " + "  ".join(f"{g}={sum(1 for c in groups[g] if not seen[feats[c][name]])}/{len(groups[g])}" for g in ("Accept", "Reject", "unflagged")))
    for name in ("domicile_in_markets", "young_summary_with_career"):
        print(f"{name:28s} true: " + "  ".join(f"{g}={sum(1 for c in groups[g] if feats[c][name])}/{len(groups[g])}" for g in ("Accept", "Reject", "unflagged")))


if __name__ == "__main__":
    main()
