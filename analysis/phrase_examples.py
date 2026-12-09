"""E5 phrase examples: exact opening words of template families whose first word the inventory masked.

Train split only; prints one short example per phrase (names masked to their first letter).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.cli import MANIFEST  # noqa: E402
from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.split import load_manifest, split_ids  # noqa: E402

PHRASES = [
    r"[^.\n]*completed (?:his|her) extra university education",
    r"[^.\n]*, (?:he|she) went on to study at",
    r"[^.\n]* years of dedication",
    r"[^.\n]*joining [^.\n]* as a ",
    r"[^.\n]*, (?:he|she) serves as a",
    r"[^.\n]* since \d{4}, (?:he|she) remains committed",
    r"[^.\n]*retiring, ",
    r"[^.\n]*inherited a beautiful",
    r"[^.\n]*has invested in additional property",
    r"[^.\n]*in prime locations across",
    r"[^.\n]*impressive collection",
    r"[^.\n]*remarkable portfolio",
    r"[^.\n]*does not have any properties",
    r"[^.\n]*Relationship Manager",
    r"[^.\n]*skiing trip in the",
    r"[^.\n]*kids? called",
    r"[^.\n]*children are named",
    r"[^.\n]*child is +named",
    r"[^.\n]*valued at approximately",
    r"[^.\n]*properties are valued",
    r"[^.\n]* is valued at",
    r"[^.\n]* is worth",
    r"[^.\n]*with an additional degree",
    r"[^.\n]*with a degree",
]


def main() -> None:
    ds = load_labelled_dataset()
    train = split_ids(load_manifest(MANIFEST))["train"]
    for phrase in PHRASES:
        rx = re.compile(phrase)
        shown = 0
        starts = {}
        for cid in train:
            for text in ds.records[cid].client_description.values():
                for m in rx.finditer(text):
                    s = m.group(0).strip()
                    first = s.split(" ")[0]
                    starts[first] = starts.get(first, 0) + 1
                    if shown < 1:
                        print(f"[{phrase[:40]}] {s[:110]}")
                        shown += 1
        print("    opening words:", dict(sorted(starts.items(), key=lambda kv: -kv[1])[:8]))


if __name__ == "__main__":
    main()
