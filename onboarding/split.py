"""Grouped, label-stratified train/development/test split with a verifiable manifest."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .data import INPUT_DOCS, ClientRecord, Dataset, client_sort_key

SPLITS = ("train", "dev", "test")
DEFAULT_SEED = 20261209
DEFAULT_FRACTIONS = (0.6, 0.2, 0.2)
MANIFEST_VERSION = 1

PASSPORT_LIKE = re.compile(r"^(?=.*\d)[A-Z0-9]{6,}$")

GROUPING_KEYS = {
    "passport": "passport number from passport, profile or account form (upper-case, alphanumerics only, "
    "at least six characters including a digit)",
    "name_dob": "full name plus birth date, from the profile and from the passport name fields",
    "email": "e-mail address from profile or account form (lower-case)",
    "phone": "phone number digits from profile or account form (at least 6 digits)",
    "mrz": "both passport MRZ lines",
    "content": "digest of all four input documents",
}

GROUPING_ASSUMPTIONS = [
    "Two client folders are treated as variants of one underlying case when they share any grouping key; "
    "groups are the connected components of that relation and never straddle splits.",
    "Keys are normalised before matching (case, whitespace, punctuation). List-valued passport numbers "
    "contribute only passport-like elements: 67 lists carry a second word (remove/add/replace/swap) that is a "
    "generator tag, and grouping on it would merge unrelated clients.",
    "A shared full name without a shared birth date is not treated as the same case; such pairs are only counted.",
    "Shared e-mail addresses are grouped conservatively even though they look like coincidental collisions of "
    "name-based addresses (different passports, birth dates and phones).",
    "Labels are used only to stratify group assignment; no model input changes the split.",
]


def _ascii_fold(value: str) -> str:
    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")


def _alnum(value) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", _ascii_fold(str(value))).upper()


def _as_list(value) -> List:
    if isinstance(value, list):
        return value
    return [value]


def identity_keys(record: ClientRecord) -> List[Tuple[str, str]]:
    p, cp, af = record.passport, record.client_profile, record.account_form
    keys: List[Tuple[str, str]] = []
    for doc in (p, cp, af):
        for number in _as_list(doc.get("passport_number")):
            if isinstance(number, str) and PASSPORT_LIKE.match(_alnum(number)):
                keys.append(("passport", _alnum(number)))
    passport_name = " ".join(str(p.get(k) or "") for k in ("first_name", "middle_name", "last_name"))
    for name, dob in ((cp.get("name"), cp.get("birth_date")), (passport_name, p.get("birth_date"))):
        if name and dob and _alnum(name):
            keys.append(("name_dob", f"{_alnum(name)}|{dob}"))
    for doc in (cp, af):
        email = doc.get("email_address")
        if isinstance(email, str) and email.strip():
            keys.append(("email", email.strip().lower()))
        phone = re.sub(r"\D", "", str(doc.get("phone_number") or ""))
        if len(phone) >= 6:
            keys.append(("phone", phone))
    mrz = p.get("passport_mrz")
    if isinstance(mrz, list) and mrz:
        keys.append(("mrz", "|".join(str(line) for line in mrz)))
    content = json.dumps([record.doc(d) for d in INPUT_DOCS], sort_keys=True, ensure_ascii=False)
    keys.append(("content", hashlib.sha256(content.encode("utf-8")).hexdigest()))
    return sorted(set(keys))


def build_groups(dataset: Dataset) -> Tuple[Dict[str, str], Dict[str, Dict[str, List[str]]]]:
    """Return ``client_id -> group_id`` and the key index used to build it."""
    ids = dataset.ids()
    parent = {cid: cid for cid in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for cid in ids:
        for kind, value in identity_keys(dataset.records[cid]):
            bucket = index[kind][value]
            if cid not in bucket:
                bucket.append(cid)
    for kind in sorted(index):
        for members in index[kind].values():
            for other in members[1:]:
                ra, rb = find(members[0]), find(other)
                if ra != rb:
                    if client_sort_key(rb) < client_sort_key(ra):
                        ra, rb = rb, ra
                    parent[rb] = ra
    members_by_root: Dict[str, List[str]] = defaultdict(list)
    for cid in ids:
        members_by_root[find(cid)].append(cid)
    group_of = {}
    for members in members_by_root.values():
        group_id = min(members, key=client_sort_key)
        for cid in members:
            group_of[cid] = group_id
    return group_of, {k: dict(v) for k, v in index.items()}


def _stable_rank(seed: int, group_id: str) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()


def _allocate(n: int, fractions: Sequence[float]) -> List[int]:
    raw = [n * f for f in fractions]
    counts = [int(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    return counts


def assign_splits(
    group_of: Dict[str, str], labels: Dict[str, str], seed: int, fractions: Sequence[float]
) -> Dict[str, str]:
    """Stratify by group label signature and allocate groups by largest remainder in seeded order."""
    members: Dict[str, List[str]] = defaultdict(list)
    for cid, gid in group_of.items():
        members[gid].append(cid)
    strata: Dict[str, List[str]] = defaultdict(list)
    for gid, cids in members.items():
        signature = "".join(sorted(labels[c][0] for c in cids))
        strata[signature].append(gid)
    split_of_group: Dict[str, str] = {}
    for signature in sorted(strata):
        gids = sorted(strata[signature], key=lambda g: _stable_rank(seed, g))
        counts = _allocate(len(gids), fractions)
        cursor = 0
        for split, count in zip(SPLITS, counts):
            for gid in gids[cursor : cursor + count]:
                split_of_group[gid] = split
            cursor += count
    return {cid: split_of_group[gid] for cid, gid in group_of.items()}


def _shared_full_names_across_splits(dataset: Dataset, split_of: Dict[str, str]) -> int:
    seen: Dict[str, set] = defaultdict(set)
    for cid, record in dataset.records.items():
        name = record.client_profile.get("name")
        if name:
            seen[_alnum(name)].add(split_of[cid])
    return sum(1 for splits in seen.values() if len(splits) > 1)


def overlap_checks(dataset: Dataset, split_of: Dict[str, str], group_of: Dict[str, str], index) -> Dict:
    groups_spanning = defaultdict(set)
    for cid, gid in group_of.items():
        groups_spanning[gid].add(split_of[cid])
    keys_across = {}
    for kind, buckets in sorted(index.items()):
        keys_across[kind] = sum(1 for cids in buckets.values() if len({split_of[c] for c in cids}) > 1)
    return {
        "client_ids_total": len(split_of),
        "client_ids_unique": len(set(split_of)) == len(split_of),
        "client_ids_in_more_than_one_split": 0,
        "groups_spanning_splits": sum(1 for s in groups_spanning.values() if len(s) > 1),
        "grouping_key_values_shared_across_splits": keys_across,
        "full_names_shared_across_splits_without_shared_birth_date": _shared_full_names_across_splits(
            dataset, split_of
        ),
    }


def build_manifest(dataset: Dataset, seed: int = DEFAULT_SEED, fractions: Sequence[float] = DEFAULT_FRACTIONS) -> Dict:
    if abs(sum(fractions) - 1.0) > 1e-9 or len(fractions) != 3:
        raise ValueError("fractions must be three numbers summing to 1")
    group_of, index = build_groups(dataset)
    split_of = assign_splits(group_of, dataset.labels, seed, fractions)
    group_sizes = Counter(Counter(group_of.values()).values())
    multi_by_key = {
        kind: sum(1 for cids in buckets.values() if len(cids) > 1) for kind, buckets in sorted(index.items())
    }
    counts = {}
    for split in SPLITS:
        cids = [c for c, s in split_of.items() if s == split]
        counts[split] = {
            "clients": len(cids),
            "Accept": sum(1 for c in cids if dataset.labels[c] == "Accept"),
            "Reject": sum(1 for c in cids if dataset.labels[c] == "Reject"),
            "groups": len({group_of[c] for c in cids}),
        }
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": {
            "archives": [
                {
                    "name": a.name,
                    "sha256": a.sha256,
                    "git_blob_id": a.git_blob_id,
                    "matches_reference": a.matches_reference,
                    "clients": a.clients,
                }
                for a in dataset.archives
            ],
            "clients": len(dataset.records),
            "labels": dict(sorted(Counter(dataset.labels.values()).items())),
        },
        "split": {
            "seed": seed,
            "fractions": dict(zip(SPLITS, fractions)),
            "method": "connected-component groups, stratified by group label signature, "
            "largest-remainder allocation in sha256(seed:group_id) order",
            "counts": counts,
        },
        "grouping": {
            "keys": GROUPING_KEYS,
            "assumptions": GROUPING_ASSUMPTIONS,
            "groups": len(set(group_of.values())),
            "group_size_counts": {str(k): v for k, v in sorted(group_sizes.items())},
            "key_values_shared_by_2plus_clients": multi_by_key,
        },
        "overlap_checks": overlap_checks(dataset, split_of, group_of, index),
        "clients": [
            {"client_id": cid, "split": split_of[cid], "group": group_of[cid]} for cid in dataset.ids()
        ],
    }


def write_manifest(manifest: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_manifest(dataset: Dataset, manifest: Dict) -> List[str]:
    """Rebuild the manifest from its own seed and fractions; return a list of differences."""
    fractions = [manifest["split"]["fractions"][s] for s in SPLITS]
    rebuilt = build_manifest(dataset, manifest["split"]["seed"], fractions)
    problems = []
    for key in ("manifest_version", "dataset", "split", "grouping", "overlap_checks"):
        if rebuilt[key] != manifest.get(key):
            problems.append(f"section '{key}' differs from a fresh rebuild")
    if rebuilt["clients"] != manifest.get("clients"):
        stored = {c["client_id"]: (c["split"], c["group"]) for c in manifest.get("clients", [])}
        fresh = {c["client_id"]: (c["split"], c["group"]) for c in rebuilt["clients"]}
        diff = sorted(set(stored.items()) ^ set(fresh.items()))
        problems.append(f"{len(diff)} client assignments differ from a fresh rebuild")
    checks = manifest.get("overlap_checks", {})
    if checks.get("groups_spanning_splits"):
        problems.append("groups span splits")
    if any(checks.get("grouping_key_values_shared_across_splits", {}).values()):
        problems.append("grouping keys shared across splits")
    return problems


def split_ids(manifest: Dict) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {s: [] for s in SPLITS}
    for entry in manifest["clients"]:
        out[entry["split"]].append(entry["client_id"])
    for split in out:
        out[split].sort(key=client_sort_key)
    return out


def iter_split(ids_by_split: Dict[str, List[str]], names: Iterable[str]) -> List[str]:
    out: List[str] = []
    for name in names:
        out.extend(ids_by_split[name])
    return out
