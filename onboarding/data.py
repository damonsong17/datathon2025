"""Read the nested challenge archives and keep labels apart from model inputs.

Each outer archive (``datathon_partN.zip``) holds one inner ``client_N.zip`` per client, and each
inner archive holds four input documents plus ``label.json``. Labels are returned in a separate
mapping; ``ClientRecord`` objects only ever carry the four input documents.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

INPUT_DOCS = ("passport", "client_profile", "account_form", "client_description")
LABEL_DOC = "label"
LABELS = ("Accept", "Reject")
ARCHIVE_NAMES = tuple(f"datathon_part{i}.zip" for i in range(1, 5))
REFERENCE_BLOB_IDS = {
    "datathon_part1.zip": "cabc161d28d06a1cea405d190100f5083d9cccfe",
    "datathon_part2.zip": "fec88cd9c71e3572cbc7054681393a20455751fb",
    "datathon_part3.zip": "f76776f516f1bf8f5560db8d8ad282c2cd0a18b6",
    "datathon_part4.zip": "584d2b63b45a34672f456c1b73a9f97c91585a70",
}
CLIENT_ID_RE = re.compile(r"^client_(\d+)$")
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ClientRecord:
    passport: dict
    client_profile: dict
    account_form: dict
    client_description: dict

    def doc(self, name: str) -> dict:
        return getattr(self, name)


@dataclass
class ArchiveInfo:
    name: str
    source: str
    size_bytes: int
    sha256: str
    git_blob_id: str
    matches_reference: Optional[bool]
    clients: int = 0


@dataclass
class Dataset:
    records: Dict[str, ClientRecord]
    labels: Dict[str, str]
    archives: List[ArchiveInfo] = field(default_factory=list)

    def ids(self) -> List[str]:
        return sorted(self.records, key=client_sort_key)


class DataError(RuntimeError):
    pass


def client_sort_key(client_id: str) -> Tuple[int, str]:
    match = CLIENT_ID_RE.match(client_id)
    return (int(match.group(1)), client_id) if match else (10 ** 12, client_id)


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_archive_bytes(name: str, archives_dir: Optional[Path], repo_root: Path) -> Tuple[bytes, str]:
    """Return archive bytes from ``archives_dir`` (default: repo root), else from git HEAD."""
    directory = Path(archives_dir) if archives_dir else repo_root
    path = directory / name
    if path.is_file():
        return path.read_bytes(), f"file:{path.name}"
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "blob", f"HEAD:{name}"],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DataError(
            f"{name} not found in {directory} and not readable from git HEAD; "
            "pass --archives-dir pointing at the four datathon_partN.zip files"
        ) from exc
    return out.stdout, f"git:HEAD:{name}"


def _parse_json(raw: bytes, where: str) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataError(f"invalid JSON in {where}: {exc}") from exc
    if not isinstance(value, dict):
        raise DataError(f"{where} is not a JSON object")
    return value


def _client_files_from_zip(inner: zipfile.ZipFile, where: str) -> Dict[str, bytes]:
    files: Dict[str, bytes] = {}
    for info in inner.infolist():
        if info.is_dir():
            continue
        base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
        if not base.endswith(".json"):
            continue
        stem = base[: -len(".json")]
        if stem in files:
            raise DataError(f"duplicate document {base} in {where}")
        files[stem] = inner.read(info)
    return files


def iter_clients_in_zip(outer: zipfile.ZipFile, where: str) -> Iterator[Tuple[str, Dict[str, bytes]]]:
    """Yield ``(client_id, {doc_stem: bytes})`` for nested (inner zip) or folder layouts."""
    names = [n for n in outer.namelist() if not n.endswith("/")]
    if len(names) != len(set(names)):
        raise DataError(f"duplicate member names in {where}")
    folders: Dict[str, Dict[str, bytes]] = {}
    for name in names:
        norm = name.replace("\\", "/")
        base = norm.rsplit("/", 1)[-1]
        if base.endswith(".zip"):
            client_id = base[: -len(".zip")]
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                yield client_id, _client_files_from_zip(inner, f"{where}/{name}")
        elif base.endswith(".json") and "/" in norm:
            client_id = norm.rsplit("/", 2)[-2]
            stem = base[: -len(".json")]
            bucket = folders.setdefault(client_id, {})
            if stem in bucket:
                raise DataError(f"duplicate document {norm} in {where}")
            bucket[stem] = outer.read(name)
    for client_id, files in folders.items():
        yield client_id, files


def _build_record(client_id: str, files: Dict[str, bytes], where: str) -> ClientRecord:
    missing = [d for d in INPUT_DOCS if d not in files]
    if missing:
        raise DataError(f"{client_id} in {where} lacks {missing}")
    docs = {d: _parse_json(files[d], f"{where}/{client_id}/{d}.json") for d in INPUT_DOCS}
    return ClientRecord(**docs)


def _read_label(client_id: str, files: Dict[str, bytes], where: str) -> str:
    if LABEL_DOC not in files:
        raise DataError(f"{client_id} in {where} has no label.json")
    label = _parse_json(files[LABEL_DOC], f"{where}/{client_id}/label.json").get("label")
    if label not in LABELS:
        raise DataError(f"{client_id} in {where} has unexpected label {label!r}")
    return label


def load_labelled_dataset(archives_dir: Optional[Path] = None, repo_root: Path = REPO_ROOT) -> Dataset:
    """Load the four labelled archives, validating client IDs and document completeness."""
    records: Dict[str, ClientRecord] = {}
    labels: Dict[str, str] = {}
    origin: Dict[str, str] = {}
    archives: List[ArchiveInfo] = []
    for name in ARCHIVE_NAMES:
        data, source = read_archive_bytes(name, archives_dir, repo_root)
        blob = git_blob_id(data)
        info = ArchiveInfo(
            name=name,
            source=source,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            git_blob_id=blob,
            matches_reference=blob == REFERENCE_BLOB_IDS.get(name) if name in REFERENCE_BLOB_IDS else None,
        )
        with zipfile.ZipFile(io.BytesIO(data)) as outer:
            for client_id, files in iter_clients_in_zip(outer, name):
                if not CLIENT_ID_RE.match(client_id):
                    raise DataError(f"unexpected client id {client_id!r} in {name}")
                if client_id in records:
                    raise DataError(f"client id {client_id} appears in {origin[client_id]} and {name}")
                records[client_id] = _build_record(client_id, files, name)
                labels[client_id] = _read_label(client_id, files, name)
                origin[client_id] = name
                info.clients += 1
        archives.append(info)
    return Dataset(records=records, labels=labels, archives=archives)


def load_inference_inputs(path: Path) -> Dict[str, ClientRecord]:
    """Load unlabelled clients from a zip or a directory; any label.json present is ignored."""
    path = Path(path)
    records: Dict[str, ClientRecord] = {}

    def add(client_id: str, files: Dict[str, bytes], where: str) -> None:
        if not CLIENT_ID_RE.match(client_id):
            raise DataError(f"unexpected client id {client_id!r} in {where}")
        record = _build_record(client_id, files, where)
        if client_id in records:
            if records[client_id] != record:
                raise DataError(f"client id {client_id} appears twice in {path} with different content")
            return
        records[client_id] = record

    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as outer:
            for client_id, files in iter_clients_in_zip(outer, path.name):
                add(client_id, files, path.name)
        return records
    if not path.is_dir():
        raise DataError(f"{path} is neither a zip archive nor a directory")
    for child in sorted(path.iterdir()):
        if child.is_file() and child.suffix == ".zip":
            with zipfile.ZipFile(child) as zf:
                nested = list(iter_clients_in_zip(zf, child.name))
                if nested:
                    for client_id, files in nested:
                        add(client_id, files, child.name)
                else:
                    add(child.stem, _client_files_from_zip(zf, child.name), child.name)
        elif child.is_dir() and CLIENT_ID_RE.match(child.name):
            files = {p.stem: p.read_bytes() for p in child.glob("*.json")}
            add(child.name, files, child.name)
    return records
