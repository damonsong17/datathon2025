"""E1 grouping check: which identity-key values are shared by several clients, and from which documents.

Question: are the large split groups real variants of one case or artefacts of placeholder values?
Inputs only (no labels). Prints masked key values (first two characters) and where they occur.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.data import load_labelled_dataset  # noqa: E402
from onboarding.split import _alnum, _as_list, identity_keys  # noqa: E402


def main() -> None:
    ds = load_labelled_dataset()
    index = defaultdict(set)
    for cid, rec in ds.records.items():
        for kind, value in identity_keys(rec):
            if kind == "passport":
                index[value].add(cid)
    for value, cids in sorted(index.items(), key=lambda kv: -len(kv[1])):
        if len(cids) < 2:
            break
        where = defaultdict(int)
        lengths = set()
        for cid in cids:
            rec = ds.records[cid]
            for doc_name in ("passport", "client_profile", "account_form"):
                raw = rec.doc(doc_name).get("passport_number")
                for item in _as_list(raw):
                    if isinstance(item, str) and _alnum(item) == value:
                        where[doc_name] += 1
                        lengths.add(len(item))
        print(f"value={value[:2]}*** len={sorted(lengths)} clients={len(cids)} occurrences_by_doc={dict(where)}")


if __name__ == "__main__":
    main()
