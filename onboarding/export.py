"""Challenge-format export (``client_id;Label`` lines, no header) and its validation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List

from .data import LABELS, REPO_ROOT, client_sort_key

TEMPLATE_PATH = REPO_ROOT / "solution.csv"
LINE_RE = re.compile(r"^(client_\d+);(Accept|Reject)$")
NEWLINE = "\r\n"


def template_format(template: Path = TEMPLATE_PATH) -> Dict:
    raw = template.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    return {
        "newline": "\r\n" if b"\r\n" in raw else "\n",
        "bom": raw.startswith(b"\xef\xbb\xbf"),
        "header": not LINE_RE.match(lines[0]) if lines else False,
        "sorted_numeric": [client_sort_key(l.split(";")[0]) for l in lines]
        == sorted(client_sort_key(l.split(";")[0]) for l in lines),
        "trailing_newline": raw.endswith(b"\n"),
    }


def write_predictions(path: Path, predictions: Dict[str, str], template: Path = TEMPLATE_PATH) -> None:
    fmt = template_format(template) if template.is_file() else {"newline": NEWLINE}
    bad = {cid: lab for cid, lab in predictions.items() if lab not in LABELS}
    if bad:
        raise ValueError(f"labels outside {LABELS}: {list(bad.items())[:3]}")
    lines = [f"{cid};{predictions[cid]}" for cid in sorted(predictions, key=client_sort_key)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(fmt["newline"].join(lines) + fmt["newline"])


def validate_export(path: Path, expected_ids: Iterable[str], template: Path = TEMPLATE_PATH) -> Dict:
    """Check one prediction per expected client ID and byte-level agreement with the template format."""
    expected = set(expected_ids)
    raw = Path(path).read_bytes()
    problems: List[str] = []
    fmt = template_format(template) if template.is_file() else None
    if raw.startswith(b"\xef\xbb\xbf"):
        problems.append("file starts with a UTF-8 BOM")
    text = raw.decode("utf-8")
    if fmt:
        nl = fmt["newline"]
        if fmt["trailing_newline"] and not text.endswith(nl):
            problems.append("missing trailing newline")
        stray = text.replace(nl, "")
        if "\r" in stray or "\n" in stray:
            problems.append(f"line endings differ from the template ({nl!r})")
    lines = text.splitlines()
    seen: Dict[str, int] = {}
    order = []
    for number, line in enumerate(lines, 1):
        match = LINE_RE.match(line)
        if not match:
            problems.append(f"line {number} does not match 'client_N;Accept|Reject'")
            continue
        cid = match.group(1)
        seen[cid] = seen.get(cid, 0) + 1
        order.append(client_sort_key(cid))
    duplicates = sorted((c for c, k in seen.items() if k > 1), key=client_sort_key)
    missing = sorted(expected - set(seen), key=client_sort_key)
    extra = sorted(set(seen) - expected, key=client_sort_key)
    if duplicates:
        problems.append(f"{len(duplicates)} duplicated client IDs")
    if missing:
        problems.append(f"{len(missing)} expected client IDs missing")
    if extra:
        problems.append(f"{len(extra)} unexpected client IDs")
    if fmt and fmt["sorted_numeric"] and order != sorted(order):
        problems.append("rows not sorted by numeric client ID as in the template")
    return {
        "path": str(Path(path).name),
        "rows": len(lines),
        "expected": len(expected),
        "valid": not problems,
        "problems": problems,
    }
