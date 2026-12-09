"""E11 plausibility features: are unflagged Rejects outside the ranges that train Accepts occupy?

Hypothesis: some defects were applied to the profile before the narrative was written, so the two
agree and only implausible values remain. For each numeric feature, prints the Accept range on the
train split and how many Accepts / unflagged Rejects fall outside the central 99.8% of Accepts.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.classifier import NON_CONSISTENT, EvidenceClassifier  # noqa: E402
from onboarding.evidence.normalize import parse_date  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def numeric(rec) -> dict:
    cp = rec.client_profile
    birth = parse_date(cp.get("birth_date"))
    issue, expiry = parse_date(cp.get("passport_issue_date")), parse_date(cp.get("passport_expiry_date"))
    school = (cp.get("secondary_school") or {}).get("graduation_year")
    degrees = [d.get("graduation_year") for d in cp.get("higher_education") or [] if isinstance(d.get("graduation_year"), int)]
    jobs = [j for j in cp.get("employment_history") or [] if isinstance(j.get("start_year"), int)]
    aum = cp.get("aum") or {}
    salaries = [j.get("salary") for j in jobs if isinstance(j.get("salary"), (int, float))]
    earned = sum(((j.get("end_year") or 2025) - j["start_year"]) * (j.get("salary") or 0) for j in jobs)
    out = {}
    if birth and isinstance(school, int):
        out["school_age"] = school - birth.year
    if degrees and isinstance(school, int):
        out["first_degree_after_school"] = degrees[0] - school
        out["degree_gap_max"] = max(b - a for a, b in zip([school] + degrees, degrees))
    if birth and jobs:
        out["first_job_age"] = jobs[0]["start_year"] - birth.year
    if len(salaries) > 1 and all(s > 0 for s in salaries):
        out["salary_jump_max"] = max(b / a for a, b in zip(salaries, salaries[1:]))
    if jobs:
        out["gap_max"] = max([b["start_year"] - (a.get("end_year") or b["start_year"]) for a, b in zip(jobs, jobs[1:])] or [0])
        out["job_len_max"] = max((j.get("end_year") or 2025) - j["start_year"] for j in jobs)
    if isinstance(aum.get("savings"), (int, float)):
        income = earned + (aum.get("inheritance") or 0)
        out["savings_over_income"] = aum["savings"] / income if income else (0.0 if aum["savings"] == 0 else 99.0)
        out["savings_over_earned"] = aum["savings"] / earned if earned else (0.0 if aum["savings"] == 0 else 99.0)
    if birth and issue:
        out["issue_age"] = (issue - birth).days / 365.25
    if issue and expiry:
        out["validity_days"] = (expiry - issue).days
    inh_year = (cp.get("inheritance_details") or {}).get("inheritance year")
    if birth and isinstance(inh_year, int):
        out["inheritance_age"] = inh_year - birth.year
    if birth:
        out["age"] = 2025 - birth.year
    return out


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    clf = EvidenceClassifier().fit({c: ds.records[c] for c in train}, {c: ds.labels[c] for c in train})
    groups = defaultdict(list)
    for cid in train:
        groups[ds.labels[cid]].append(cid)
        if ds.labels[cid] == "Reject":
            flags = [e for e in clf.evidence(ds.records[cid]) if e.outcome in NON_CONSISTENT and e.check != "internal.passport_expired"]
            if not flags:
                groups["unflagged"].append(cid)
    feats = {cid: numeric(ds.records[cid]) for cid in train}
    names = sorted({k for f in feats.values() for k in f})
    print(f"{'feature':26s} {'Accept range':>22s} {'Accept out':>10s} {'unflagged out':>14s} {'all Reject out':>15s}")
    for name in names:
        values = sorted(feats[c][name] for c in groups["Accept"] if name in feats[c])
        lo, hi = values[int(0.001 * len(values))], values[int(0.999 * len(values)) - 1]
        amin, amax = values[0], values[-1]

        def out(ids, a=amin, b=amax):
            return sum(1 for c in ids if name in feats[c] and not a <= feats[c][name] <= b)

        print(f"{name:26s} {f'[{amin:.4g}, {amax:.4g}]':>22s} {out(groups['Accept'], lo, hi):10d} "
              f"{out(groups['unflagged']):14d} {out(groups['Reject']):15d}")


if __name__ == "__main__":
    main()
