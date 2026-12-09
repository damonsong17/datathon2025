"""E7 narrative conventions, measured on train Accepts (with Reject counts for contrast).

Questions: which reference date makes stated ages agree with birth dates; which profile field "comes
from <country>" refers to; how career length and "after N years of dedication" are counted; whether
the identity-sentence position is the latest job; and how often name mentions differ from the profile.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.narrative import parse_description  # noqa: E402
from onboarding.evidence.normalize import age_on, norm_text, parse_date  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    rows = []
    for cid in train:
        rec = ds.records[cid]
        rows.append((cid, ds.labels[cid], rec, parse_description(rec.client_description)))

    ages = []
    for cid, label, rec, parsed in rows:
        birth = parse_date(rec.client_profile.get("birth_date"))
        for f in parsed.of("age_country", "age_position", "age_retired"):
            if birth:
                ages.append((label, birth, int(f.slots["age"])))
    best = []
    day = date(2024, 1, 1)
    while day <= date(2026, 6, 30):
        best.append((sum(1 for lab, b, a in ages if lab == "Accept" and age_on(b, day) == a), day))
        day += timedelta(days=1)
    top = max(best)[0]
    window = [d for n, d in best if n == top]
    print(f"age facts (Accept): {sum(1 for r in ages if r[0] == 'Accept')}; best agreement {top} on {window[0]}..{window[-1]}")
    ref = window[0]
    print("age agreement at that date by label:", Counter((lab, age_on(b, ref) == a) for lab, b, a in ages))

    country = Counter()
    for cid, label, rec, parsed in rows:
        for f in parsed.of("age_country", "age_position", "age_retired"):
            c = norm_text(f.slots["country"])
            country[(label, "domicile" if c == norm_text(rec.client_profile.get("country_of_domicile")) else "-",
                     "passport_country" if c == norm_text(rec.passport.get("country")) else "-")] += 1
    print("country matches:", dict(country))

    pos = Counter()
    retired = Counter()
    for cid, label, rec, parsed in rows:
        jobs = rec.client_profile.get("employment_history") or []
        for f in parsed.of("age_position", "age_retired"):
            p = norm_text(f.slots["position"])
            last = norm_text(jobs[-1]["position"]) if jobs else None
            anyp = any(norm_text(j["position"]) == p for j in jobs)
            pos[(label, f.kind, p == last, anyp)] += 1
        if jobs:
            is_ret = jobs[-1].get("end_year") is not None
            said_ret = bool(parsed.of("age_retired"))
            said_pos = bool(parsed.of("age_position"))
            retired[(label, is_ret, said_ret, said_pos)] += 1
    print("identity position (label, kind, ==last, ==any):", dict(pos))
    print("retired (label, last job ended, age_retired stated, age_position stated):", dict(retired))

    exp = Counter()
    for year in (2024, 2025, 2026):
        n = 0
        for cid, label, rec, parsed in rows:
            jobs = rec.client_profile.get("employment_history") or []
            for f in parsed.of("experience"):
                if jobs and label == "Accept":
                    n += int(f.slots["years"]) == year - jobs[0]["start_year"]
        exp[year] = n
    print("experience agreement (Accept) by reference year:", dict(exp),
          "of", sum(1 for _, lab, rec, p in rows for f in p.of("experience") if lab == "Accept"))

    after = Counter()
    spent = Counter()
    for cid, label, rec, parsed in rows:
        jobs = rec.client_profile.get("employment_history") or []
        njobs = [f for f in parsed.facts if f.section == "Occupation History" and f.kind.startswith("job")]
        for i, f in enumerate(njobs):
            if i >= len(jobs):
                continue
            if f.kind == "job_after" and i > 0:
                n = int(f.slots["years"])
                after[(label, "start-prev_start" if n == jobs[i]["start_year"] - jobs[i - 1]["start_year"] else
                       "start-first_start" if n == jobs[i]["start_year"] - jobs[0]["start_year"] else
                       "start-prev_end" if jobs[i - 1].get("end_year") and n == jobs[i]["start_year"] - jobs[i - 1]["end_year"] else "other")] += 1
            if f.kind == "job_duration":
                n = int(f.slots["years"])
                end = jobs[i].get("end_year")
                spent[(label, "end-start" if end and n == end - jobs[i]["start_year"] else
                       "2025-start" if end is None and n == 2025 - jobs[i]["start_year"] else "other")] += 1
    print("after N years of dedication:", dict(after))
    print("spent N years:", dict(spent))

    counts = Counter()
    for cid, label, rec, parsed in rows:
        jobs = rec.client_profile.get("employment_history") or []
        njobs = [f for f in parsed.facts if f.section == "Occupation History" and f.kind.startswith("job")]
        degs = parsed.of("degree")
        counts[(label, "jobs", len(njobs) == len(jobs))] += 1
        counts[(label, "degrees", len(degs) == len(rec.client_profile.get("higher_education") or []))] += 1
    print("count agreement:", dict(sorted(counts.items())))

    names = Counter()
    examples = []
    for cid, label, rec, parsed in rows:
        full = norm_text(rec.client_profile.get("name"))
        first = norm_text(rec.passport.get("first_name"))
        for f in parsed.facts:
            if "name" in f.slots:
                ok = norm_text(f.slots["name"]) == full
                names[(label, "full", ok)] += 1
                if not ok and label == "Accept" and len(examples) < 6:
                    examples.append((f.kind, f.slots["name"], rec.client_profile.get("name"), rec.passport.get("first_name")))
            if "first" in f.slots:
                names[(label, "first", norm_text(f.slots["first"]) == first)] += 1
    print("name mentions:", dict(sorted(names.items())))
    for e in examples:
        print("   accept example:", e)


if __name__ == "__main__":
    main()
