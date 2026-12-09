"""Command-line interface: ``python -m onboarding <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from .data import REPO_ROOT, load_inference_inputs, load_labelled_dataset
from .export import validate_export, write_predictions
from .split import (
    DEFAULT_FRACTIONS,
    DEFAULT_SEED,
    build_manifest,
    load_manifest,
    split_ids,
    verify_manifest,
    write_manifest,
)

ARTIFACTS = REPO_ROOT / "artifacts"
RESULTS = REPO_ROOT / "results"
MANIFEST = ARTIFACTS / "split_manifest.json"


def _load(args):
    t0 = time.perf_counter()
    dataset = load_labelled_dataset(Path(args.archives_dir) if args.archives_dir else None)
    seconds = time.perf_counter() - t0
    for info in dataset.archives:
        flag = "matches reference" if info.matches_reference else "DIFFERS FROM REFERENCE"
        print(f"  {info.name}: {info.clients} clients from {info.source} ({flag})")
    print(f"  loaded {len(dataset.records)} clients in {seconds:.1f} s")
    return dataset, seconds


def _ensure_manifest(dataset, path: Path, seed: int, fractions, rebuild: bool) -> dict:
    if path.is_file() and not rebuild:
        manifest = load_manifest(path)
        problems = verify_manifest(dataset, manifest)
        if problems:
            raise SystemExit("split manifest failed verification: " + "; ".join(problems))
        print(f"  split manifest verified: {path.relative_to(REPO_ROOT)}")
        return manifest
    manifest = build_manifest(dataset, seed, fractions)
    write_manifest(manifest, path)
    print(f"  split manifest written: {path.relative_to(REPO_ROOT)}")
    return manifest


def cmd_split(args) -> None:
    dataset, _ = _load(args)
    manifest = _ensure_manifest(dataset, Path(args.manifest), args.seed, args.fractions, args.rebuild)
    print(json.dumps({"counts": manifest["split"]["counts"], "overlap_checks": manifest["overlap_checks"]}, indent=1))


def cmd_parity(args) -> None:
    from .parity import team_stage1_file_parity, whole_archive_counts

    dataset, _ = _load(args)
    report = {"team_stage1_file": team_stage1_file_parity(dataset), "whole_archive": whole_archive_counts(dataset)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "parity.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def cmd_benchmark(args) -> None:
    from .benchmark import comparisons, run_methods, write_results
    from .methods import default_method_names
    from .freeze import check_freeze

    dataset, load_s = _load(args)
    manifest = _ensure_manifest(dataset, Path(args.manifest), DEFAULT_SEED, DEFAULT_FRACTIONS, False)
    methods = args.methods or default_method_names()
    splits = ["train", "dev", "test"] if args.final else args.splits
    if "test" in splits:
        frozen = check_freeze()
        print(f"  candidate frozen at {frozen['frozen_at']} (source hash {frozen['source_sha256'][:12]})")
    if args.final:
        from .parity import team_stage1_file_parity, whole_archive_counts

        parity = {"team_stage1_file": team_stage1_file_parity(dataset), "whole_archive": whole_archive_counts(dataset)}
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "parity.json").write_text(json.dumps(parity, indent=1) + "\n", encoding="utf-8")
        orig, ref = parity["whole_archive"]["original_stages_1_2"], parity["whole_archive"]["reference_rules_17"]
        print(f"  parity: team stage-1 file disagreements {parity['team_stage1_file'].get('disagreements')}; "
              f"original {orig['rejects_caught']}/{orig['accepts_rejected']} (audit match {orig['matches_audit']}); "
              f"reference {ref['rejects_caught']}/{ref['accepts_rejected']} (audit match {ref['matches_audit']})")
    results = run_methods(dataset, manifest, methods, splits, ARTIFACTS, load_s)
    candidate = args.candidate if args.candidate in methods else None
    cmp_rows = []
    if candidate:
        for split in splits:
            cmp_rows += comparisons(dataset, results, candidate, [m for m in methods if m != candidate], split)
    stem = args.stem or ("benchmark_final" if args.final else "benchmark_" + "_".join(splits))
    title = "Held-out benchmark (post-competition extension)" if args.final else f"Benchmark on {', '.join(splits)}"
    write_results(results, RESULTS, stem, title, cmp_rows)
    print((RESULTS / f"{stem}.md").read_text(encoding="utf-8"))


def cmd_explain(args) -> None:
    from .explain import render
    from .methods import make
    from .redact import redact_decision

    dataset, _ = _load(args)
    if args.input:
        records = load_inference_inputs(Path(args.input))
    else:
        if not args.client or args.client not in dataset.records:
            raise SystemExit("pass --client with a known client id, or --input with a folder of client folders")
        records = {args.client: dataset.records[args.client]}
    if args.client and args.client in records:
        records = {args.client: records[args.client]}
    method = make(args.method)
    if method.needs_fit:
        manifest = load_manifest(Path(args.manifest))
        train = split_ids(manifest)["train"]
        method.fit({c: dataset.records[c] for c in train}, {c: dataset.labels[c] for c in train})
    for cid, record in sorted(records.items()):
        decision = method.decide(record).as_dict()
        if args.redact:
            decision = redact_decision(decision, record)
        if args.json:
            print(json.dumps({"client_id": cid, **decision}, indent=1, ensure_ascii=False, default=str))
        else:
            print(render(decision, cid))
            print()


def cmd_predict(args) -> None:
    from .methods import make

    records = load_inference_inputs(Path(args.input))
    method = make(args.method)
    if method.needs_fit:
        dataset, _ = _load(args)
        manifest = load_manifest(Path(args.manifest))
        train = split_ids(manifest)["train"]
        method.fit({c: dataset.records[c] for c in train}, {c: dataset.labels[c] for c in train})
    preds = {cid: method.decide(rec).label for cid, rec in records.items()}
    out = Path(args.out)
    write_predictions(out, preds)
    print(json.dumps(validate_export(out, records), indent=1))


def cmd_freeze(args) -> None:
    from .freeze import write_freeze

    record = write_freeze(args.candidate, args.note)
    print(json.dumps(record, indent=1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m onboarding", description=__doc__)
    parser.add_argument("--archives-dir", help="folder holding datathon_part1..4.zip (default: repo root, then git HEAD)")
    parser.add_argument("--manifest", default=str(MANIFEST), help="split manifest path")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split", help="build or verify the train/dev/test split manifest")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--fractions", type=float, nargs=3, default=list(DEFAULT_FRACTIONS))
    p.add_argument("--rebuild", action="store_true", help="overwrite an existing manifest")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("parity", help="whole-archive parity checks of the ported baselines")
    p.set_defaults(func=cmd_parity)

    p = sub.add_parser("benchmark", help="score methods on manifest splits and write the results table")
    p.add_argument("--splits", nargs="+", default=["train", "dev"], choices=["train", "dev", "test"])
    p.add_argument("--final", action="store_true", help="score train, dev and the held-out test split (needs a freeze)")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--stem", help="output file stem under results/")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("explain", help="print the evidence behind decisions (local use)")
    p.add_argument("--client", help="client id from the labelled archives (or from --input)")
    p.add_argument("--input", help="zip or folder of client folders to explain instead (e.g. examples/synthetic_clients)")
    p.add_argument("--method", default="candidate")
    p.add_argument("--redact", action="store_true", help="mask names, numbers and contact details")
    p.add_argument("--json", action="store_true", help="print the full decision record as JSON")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("predict", help="label unlabelled clients and export in the challenge format")
    p.add_argument("--input", required=True, help="zip archive or folder of client folders/zips")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default="candidate")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("freeze", help="record the candidate configuration and source hash before the test run")
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_freeze)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
