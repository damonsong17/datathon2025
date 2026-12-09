"""E4 attitude sentences: do the risk/experience sentences in Wealth Summary contradict the profile?

Question: the template inventory shows sentences such as "has a low risk tolerance" only in Rejects.
Do they disagree with investment_risk_profile / investment_experience, or appear regardless? Train only.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402

ATTITUDE = re.compile(
    r"(?:He|She) (?:is not pushed back|is still learning|is cautious|has a low risk|is not afraid|is willing to take|"
    r"is not confident|is open to|feels confident|takes pride|is risk-averse|enjoys exploring)[^.]*\.",
)


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    table = Counter()
    sections = Counter()
    for cid in train:
        rec = ds.records[cid]
        for section, text in rec.client_description.items():
            for m in ATTITUDE.finditer(text):
                sentence = re.sub(r"^(He|She) ", "", m.group(0))
                cp = rec.client_profile
                table[(sentence[:60], cp.get("investment_risk_profile"), cp.get("investment_experience"), ds.labels[cid])] += 1
                sections[(section, ds.labels[cid])] += 1
    print("sections:", dict(sections))
    for (sentence, risk, exp, label), n in sorted(table.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2] or "")):
        print(f"{n:4d} {label:6s} risk={risk!s:13s} exp={exp!s:13s} | {sentence}")


if __name__ == "__main__":
    main()
