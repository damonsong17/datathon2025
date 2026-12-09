"""E10 candidate defects: do the patterns seen in unflagged Rejects also occur in Accepts? (train only)

Candidates: zero salary, postal-code shape per country, phone shape per country, years equal to the
reference year, a property described as inherited without any inheritance, passport validity length
per country, e-mail local part versus name. Prints counts for Accepts, all Rejects, and the Rejects
that no current check flags.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier  # noqa: E402
from onboarding.evidence.normalize import parse_date  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def shape(text: str) -> str:
    return re.sub(r"\d", "9", str(text))


def ascii_fold(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def features(rec) -> dict:
    cp, af, p = rec.client_profile, rec.account_form, rec.passport
    jobs = cp.get("employment_history") or []
    degrees = cp.get("higher_education") or []
    issue, expiry = parse_date(cp.get("passport_issue_date")), parse_date(cp.get("passport_expiry_date"))
    country = cp.get("country_of_domicile")
    postal = str((cp.get("address") or {}).get("postal code", ""))
    phone = str(cp.get("phone_number") or "")
    local = str(cp.get("email_address") or "").split("@")[0]
    expected_local = ascii_fold(f"{p.get('first_name', '')}.{p.get('last_name', '')}").lower().replace(" ", "")
    desc = " ".join(t for t in rec.client_description.values() if isinstance(t, str))
    return {
        "salary_zero": any(j.get("salary") == 0 for j in jobs),
        "postal_shape": (country, shape(postal)),
        "postal_leading_zero": postal.startswith("0"),
        "phone_shape": (country, shape(phone)),
        "degree_year_eq_2025": any(d.get("graduation_year") == 2025 for d in degrees),
        "job_end_eq_2025": any(j.get("end_year") == 2025 for j in jobs),
        "job_start_eq_2025": any(j.get("start_year") == 2025 for j in jobs),
        "inherited_property_no_inheritance": "inherited a beautiful" in desc and not (cp.get("aum") or {}).get("inheritance"),
        "validity_days": (p.get("country"), (expiry - issue).days if issue and expiry else None),
        "email_local_is_first_last": local == expected_local,
    }


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    clf = EvidenceClassifier().fit({c: ds.records[c] for c in train}, {c: ds.labels[c] for c in train})
    groups = defaultdict(list)
    for cid in train:
        label = ds.labels[cid]
        groups[label].append(cid)
        if label == "Reject":
            flags = [e for e in clf.evidence(ds.records[cid]) if e.outcome in NON_CONSISTENT and e.check != "internal.passport_expired"]
            if not flags:
                groups["Reject_unflagged"].append(cid)
    feats = {cid: features(ds.records[cid]) for cid in train}
    for name in ("salary_zero", "postal_leading_zero", "degree_year_eq_2025", "job_end_eq_2025", "job_start_eq_2025",
                 "inherited_property_no_inheritance", "email_local_is_first_last"):
        row = {g: sum(1 for c in ids if feats[c][name]) for g, ids in groups.items()}
        print(f"{name:36s} " + "  ".join(f"{g}={row[g]}/{len(groups[g])}" for g in ("Accept", "Reject", "Reject_unflagged")))
    for name in ("postal_shape", "phone_shape", "validity_days"):
        accept_values = Counter(feats[c][name] for c in groups["Accept"])
        unseen = {g: sum(1 for c in ids if accept_values[feats[c][name]] == 0) for g, ids in groups.items()}
        print(f"{name + ' unseen among Accepts':36s} " + "  ".join(f"{g}={unseen[g]}/{len(groups[g])}" for g in ("Accept", "Reject", "Reject_unflagged")))
        examples = Counter(feats[c][name] for c in groups["Reject_unflagged"] if accept_values[feats[c][name]] == 0)
        print("    unflagged examples:", examples.most_common(6))


if __name__ == "__main__":
    main()
