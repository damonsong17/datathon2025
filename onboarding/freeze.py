"""Freeze record: candidate configuration and source hash, checked before any held-out test run."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict

from .data import REPO_ROOT

FREEZE_PATH = REPO_ROOT / "artifacts" / "freeze.json"
FINAL_RESULTS = REPO_ROOT / "results" / "benchmark_final.json"
PACKAGE = REPO_ROOT / "onboarding"


def source_hashes() -> Dict[str, str]:
    files = sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)
    return {
        p.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in files
    }


def combined_hash(hashes: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()


def _git_head() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, check=True)
        return out.stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_freeze(candidate: str, note: str = "") -> Dict:
    from .methods import make

    if FINAL_RESULTS.exists():
        raise SystemExit(
            "a held-out result already exists (results/benchmark_final.json); re-freezing after seeing test "
            "results is not allowed by this protocol"
        )
    method = make(candidate)
    hashes = source_hashes()
    record = {
        "candidate": candidate,
        "description": method.description,
        "config": getattr(method, "config", lambda: {})(),
        "frozen_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "git_head": _git_head(),
        "source_sha256": combined_hash(hashes),
        "source_files": hashes,
        "note": note,
    }
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def check_freeze() -> Dict:
    if not FREEZE_PATH.is_file():
        raise SystemExit("no freeze record; run `python -m onboarding freeze` before scoring the test split")
    record = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    current = source_hashes()
    if combined_hash(current) != record["source_sha256"]:
        changed = sorted(k for k in set(current) | set(record["source_files"]) if current.get(k) != record["source_files"].get(k))
        raise SystemExit(f"package source changed since the freeze: {changed}")
    return record
