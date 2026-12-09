"""E3 template inventory: delexicalised sentence templates per description section (train split only).

Question: how many phrasings does the narrative generator use per section, so that a deterministic
span extractor can cover them? Profile values (names, schools, companies, amounts, years, places)
are replaced by placeholders; remaining capitalised words become {Cap}. Writes
artifacts/analysis/templates.txt (local) and prints coverage counts.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import REPO_ROOT, load_labelled_dataset  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402

PRONOUNS = r"\b(he|she|his|her|him|himself|herself|He|She|His|Her|Him)\b"


def sentences(text: str):
    for line in re.split(r"\n+", text):
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line.strip()):
            if part.strip():
                yield part.strip()


def delex(sentence: str, rec) -> str:
    p, cp = rec.passport, rec.client_profile
    values = []
    values.append((cp.get("name"), "{NAME}"))
    for k in ("first_name", "middle_name", "last_name"):
        values.append((p.get(k), "{NAMEPART}"))
    values.append(((cp.get("secondary_school") or {}).get("name"), "{SCHOOL}"))
    for e in cp.get("higher_education") or []:
        values.append((e.get("university"), "{UNI}"))
    for e in cp.get("employment_history") or []:
        values.append((e.get("company"), "{COMPANY}"))
        values.append((e.get("position"), "{POSITION}"))
    for e in cp.get("real_estate_details") or []:
        values.append((e.get("property location"), "{LOC}"))
        values.append((e.get("property type"), "{PTYPE}"))
    inh = cp.get("inheritance_details") or {}
    values.append((inh.get("relationship"), "{REL}"))
    values.append((inh.get("profession"), "{PROF}"))
    values.append((cp.get("currency"), "{CUR}"))
    values.append((cp.get("country_of_domicile"), "{COUNTRY}"))
    values.append((p.get("country"), "{COUNTRY}"))
    values.append((cp.get("nationality"), "{NAT}"))
    values.append(((cp.get("address") or {}).get("city"), "{CITY}"))
    values = [(str(v), tag) for v, tag in values if isinstance(v, str) and len(v) >= 2]
    values.sort(key=lambda vt: -len(vt[0]))
    out = sentence
    for value, tag in values:
        out = out.replace(value, tag)
    out = re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{5,}", "{AMOUNT}", out)
    out = re.sub(r"\b(19|20)\d{2}\b", "{YEAR}", out)
    out = re.sub(r"\b\d{1,4}\b", "{N}", out)
    out = re.sub(PRONOUNS, "{P}", out)
    out = re.sub(r"(?<![{\w])([A-ZÀ-Ý][\w'’\-\.&]*)(?:\s+[A-ZÀ-Ý][\w'’\-\.&]*)*", "{Cap}", out)
    return out


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    templates = defaultdict(Counter)
    labels_by_template = defaultdict(Counter)
    for cid in train:
        rec = ds.records[cid]
        for section, text in rec.client_description.items():
            for s in sentences(text):
                t = delex(s, rec)
                templates[section][t] += 1
                labels_by_template[(section, t)][ds.labels[cid]] += 1
    lines = []
    for section, counter in templates.items():
        total = sum(counter.values())
        lines.append(f"\n===== {section}: {len(counter)} templates, {total} sentences =====")
        for t, n in counter.most_common():
            lab = labels_by_template[(section, t)]
            lines.append(f"{n:6d}  A={lab['Accept']:<5d} R={lab['Reject']:<5d} {t}")
        print(f"{section}: {len(counter)} templates over {total} sentences; top-50 cover "
              f"{sum(n for _, n in counter.most_common(50)) / total:.1%}")
    path = REPO_ROOT / "artifacts" / "analysis" / "templates.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
