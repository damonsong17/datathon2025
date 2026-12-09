"""E6 extractor coverage: how much description text the templates cover, by label (train split only).

Question: does the template set cover the narrative generator's phrasing, and is uncovered text
(residue) concentrated in Rejects? Prints coverage statistics and the most frequent residue shapes;
with --show N also prints parsed facts for N train clients (local inspection).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.evidence.narrative import parse_description  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402


def shape(text: str) -> str:
    text = re.sub(r"\d[\d,.]*", "#", text)
    text = re.sub(r"[A-ZÀ-Ý][\w'’\-]*", "X", text)
    return text[:100]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    with_residue = Counter()
    residue_shapes = Counter()
    chars_total = chars_residue = 0
    kinds = Counter()
    for i, cid in enumerate(train):
        rec = ds.records[cid]
        parsed = parse_description(rec.client_description)
        label = ds.labels[cid]
        chars_total += sum(len(t) for t in rec.client_description.values() if isinstance(t, str))
        chars_residue += sum(len(r[2]) for r in parsed.residue)
        with_residue[(label, bool(parsed.residue))] += 1
        for section, _, text in parsed.residue:
            residue_shapes[(section, shape(text), label)] += 1
        for f in parsed.facts:
            kinds[f.kind] += 1
        if i < args.show:
            print(f"\n=== {cid} [{label}]")
            for f in parsed.facts:
                print(f"  {f.section[:10]:10s} {f.kind:16s} {f.span} {f.slots}")
            for r in parsed.residue:
                print(f"  RESIDUE {r}")
    print(f"\ncharacters covered: {1 - chars_residue / chars_total:.4%}")
    print("clients with residue:", dict(with_residue))
    print("fact kinds:", dict(kinds.most_common()))
    print("\nmost frequent residue shapes (section, shape, label):")
    for (section, s, label), n in residue_shapes.most_common(40):
        print(f"{n:5d} {label:6s} {section[:12]:12s} {s}")


if __name__ == "__main__":
    main()
