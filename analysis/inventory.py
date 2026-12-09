"""E0 inventory: schema, value types and shared identity keys across the 10,000 labelled clients.

Question: which input fields identify the same underlying case, so that variants can be grouped
before the train/development/test split? Uses inputs only, except one aggregate count of label
mixtures inside multi-member groups. Writes analysis/outputs/inventory.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onboarding.data import INPUT_DOCS, load_labelled_dataset  # noqa: E402


def type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return type(value).__name__
    if isinstance(value, str):
        return "empty_str" if value == "" else "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def leaf_paths(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from leaf_paths(value, f"{prefix}.{key}" if prefix else key)
    elif isinstance(obj, list):
        if not obj:
            yield f"{prefix}[]", "empty_list"
        for item in obj:
            yield from leaf_paths(item, f"{prefix}[]")
    else:
        yield prefix, type_name(obj)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def main() -> None:
    start = time.perf_counter()
    ds = load_labelled_dataset()
    load_s = time.perf_counter() - start
    ids = ds.ids()

    schema = {doc: defaultdict(Counter) for doc in INPUT_DOCS}
    top_keys = {doc: Counter() for doc in INPUT_DOCS}
    for cid in ids:
        rec = ds.records[cid]
        for doc in INPUT_DOCS:
            data = rec.doc(doc)
            top_keys[doc][tuple(data.keys())] += 1
            for path, tname in leaf_paths(data):
                schema[doc][path][tname] += 1

    def key_values(cid):
        rec = ds.records[cid]
        p, cp, af, cd = rec.passport, rec.client_profile, rec.account_form, rec.client_description
        out = {
            "passport_number@passport": p.get("passport_number"),
            "passport_number@profile": cp.get("passport_number"),
            "passport_number@account": af.get("passport_number"),
            "name@profile": cp.get("name"),
            "name_dob@profile": (cp.get("name"), cp.get("birth_date")),
            "email@profile": cp.get("email_address"),
            "phone@profile": cp.get("phone_number"),
            "mrz@passport": tuple(p.get("passport_mrz") or []),
            "description_digest": digest(cd),
            "profile_digest": digest(cp),
            "full_digest": digest([rec.doc(d) for d in INPUT_DOCS]),
        }
        return {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in out.items()}

    shared = {}
    index = defaultdict(lambda: defaultdict(list))
    for cid in ids:
        for key, value in key_values(cid).items():
            if value in (None, "", "[]", ()):
                continue
            index[key][value if not isinstance(value, tuple) else json.dumps(value)].append(cid)
    for key, buckets in index.items():
        multi = [members for members in buckets.values() if len(members) > 1]
        shared[key] = {
            "distinct_values": len(buckets),
            "values_shared_by_2plus_clients": len(multi),
            "clients_in_shared_values": sum(len(m) for m in multi),
            "max_clients_per_value": max((len(m) for m in multi), default=1),
        }

    parent = {cid: cid for cid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    group_keys = ["passport_number@passport", "name_dob@profile", "email@profile", "phone@profile"]
    for key in group_keys:
        for members in index[key].values():
            for other in members[1:]:
                ra, rb = find(members[0]), find(other)
                if ra != rb:
                    parent[rb] = ra
    groups = defaultdict(list)
    for cid in ids:
        groups[find(cid)].append(cid)
    sizes = Counter(len(m) for m in groups.values())
    mixed = Counter()
    for members in groups.values():
        if len(members) > 1:
            mixed[tuple(sorted(Counter(ds.labels[m] for m in members).items()))] += 1

    out = {
        "clients": len(ids),
        "load_seconds": round(load_s, 2),
        "archives": [a.__dict__ for a in ds.archives],
        "label_counts": Counter(ds.labels.values()),
        "top_level_key_orders": {doc: len(c) for doc, c in top_keys.items()},
        "schema": {doc: {path: dict(c) for path, c in sorted(paths.items())} for doc, paths in schema.items()},
        "shared_keys": shared,
        "grouping_keys_tried": group_keys,
        "group_size_counts": {str(k): v for k, v in sorted(sizes.items())},
        "multi_member_group_label_mix": {str(k): v for k, v in mixed.items()},
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("clients", "load_seconds", "label_counts", "shared_keys", "group_size_counts", "multi_member_group_label_mix", "top_level_key_orders")}, indent=2, default=str))


if __name__ == "__main__":
    main()
