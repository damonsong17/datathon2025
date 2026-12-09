"""Run methods on manifest splits, score every final prediction, export and validate predictions."""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .data import Dataset, client_sort_key
from .decision import Decision
from .export import validate_export, write_predictions
from .methods import make
from .metrics import confusion, paired_comparison
from .split import split_ids


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.2f}"


def run_methods(
    dataset: Dataset,
    manifest: Dict,
    method_names: Sequence[str],
    splits: Sequence[str],
    artifacts_dir: Path,
    load_seconds: Optional[float] = None,
    save_decisions: bool = True,
) -> Dict:
    ids_by_split = split_ids(manifest)
    train_ids = ids_by_split["train"]
    train_records = {cid: dataset.records[cid] for cid in train_ids}
    train_labels = {cid: dataset.labels[cid] for cid in train_ids}
    rows: List[Dict] = []
    predictions: Dict[str, Dict[str, Dict[str, str]]] = {}
    configs: Dict[str, Dict] = {}
    for name in method_names:
        method = make(name)
        t0 = time.perf_counter()
        method.fit(train_records, train_labels)
        fit_s = time.perf_counter() - t0
        config = getattr(method, "config", None)
        configs[name] = config() if callable(config) else {}
        predictions[name] = {}
        for split in splits:
            ids = ids_by_split[split]
            t0 = time.perf_counter()
            decisions: Dict[str, Decision] = {cid: method.decide(dataset.records[cid]) for cid in ids}
            predict_s = time.perf_counter() - t0
            preds = {cid: d.label for cid, d in decisions.items()}
            predictions[name][split] = preds
            conf = confusion(dataset.labels, preds, ids)
            export_path = artifacts_dir / "predictions" / f"{name}__{split}.csv"
            write_predictions(export_path, preds)
            export_check = validate_export(export_path, ids)
            if save_decisions:
                path = artifacts_dir / "decisions" / f"{name}__{split}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    for cid in sorted(ids, key=client_sort_key):
                        entry = {"client_id": cid, "truth": dataset.labels[cid]}
                        entry.update(decisions[cid].as_dict())
                        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            statuses = Counter(d.status for d in decisions.values())
            rows.append(
                {
                    "method": name,
                    "description": method.description,
                    "split": split,
                    "confusion": conf.as_dict(),
                    "coverage": sum(1 for d in decisions.values() if d.covered) / len(ids),
                    "status_counts": dict(sorted(statuses.items())),
                    "decided_by_counts": dict(Counter(d.decided_by for d in decisions.values()).most_common()),
                    "evidence_errors": sum(1 for d in decisions.values() for e in d.evidence if e.outcome == "error"),
                    "fit_seconds": fit_s,
                    "predict_seconds": predict_s,
                    "ms_per_client": 1000 * predict_s / len(ids),
                    "paid_inference_cost": 0.0,
                    "export": export_check,
                }
            )
    return {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "dataset_load_seconds": load_seconds,
        },
        "split_counts": manifest["split"]["counts"],
        "rows": rows,
        "method_configs": configs,
        "predictions": predictions,
    }


def comparisons(dataset: Dataset, results: Dict, candidate: str, references: Sequence[str], split: str) -> List[Dict]:
    preds = results["predictions"]
    if candidate not in preds or split not in preds[candidate]:
        return []
    ids = sorted(preds[candidate][split], key=client_sort_key)
    out = []
    for ref in references:
        if ref == candidate or ref not in preds or split not in preds[ref]:
            continue
        cmp = paired_comparison(dataset.labels, preds[ref][split], preds[candidate][split], ids)
        cmp.update(reference=ref, candidate=candidate, split=split)
        out.append(cmp)
    return out


def results_markdown(results: Dict, title: str, comparisons_rows: Sequence[Dict] = ()) -> str:
    lines = [f"# {title}", ""]
    env = results["environment"]
    if env.get("dataset_load_seconds") is not None:
        lines.append(
            f"Python {env['python']} on {env['platform']}; reading the archives took {env['dataset_load_seconds']:.1f} s "
            "(shared by all methods, not included below). Reject is the positive class. Coverage is the share of "
            "clients decided by an explicit rule firing or by evidence (including an all-consistent Accept), rather "
            "than by a default label or a review mapping. Fit is done once per method on the training split; "
            "prediction time is single-process wall clock for the split. No method makes paid inference calls "
            "(cost 0)."
        )
    lines.append("")
    header = (
        "| Method | Split | n | Accuracy % [95% CI] | TP | FP | TN | FN | Reject recall % | "
        "Accept false-rejection % | Coverage % | Fit s | Predict s | ms/client | Export valid |"
    )
    lines += [header, "|" + "---|" * 15]
    for row in results["rows"]:
        c = row["confusion"]
        lo, hi = c["accuracy_ci95"]
        lines.append(
            f"| {row['method']} | {row['split']} | {c['n']} | {_fmt_pct(c['accuracy'])} "
            f"[{_fmt_pct(lo)}, {_fmt_pct(hi)}] | {c['tp']} | {c['fp']} | {c['tn']} | {c['fn']} | "
            f"{_fmt_pct(c['reject_recall'])} | {_fmt_pct(c['accept_false_rejection_rate'])} | "
            f"{_fmt_pct(row['coverage'])} | {row['fit_seconds']:.1f} | {row['predict_seconds']:.2f} | "
            f"{row['ms_per_client']:.2f} | {'yes' if row['export']['valid'] else 'NO'} |"
        )
    if comparisons_rows:
        lines += [
            "",
            "## Paired comparisons",
            "",
            "| Split | Candidate | Reference | Accuracy change (pp) | Only reference correct | "
            "Only candidate correct | Exact McNemar p |",
            "|---|---|---|---|---|---|---|",
        ]
        for cmp in comparisons_rows:
            lines.append(
                f"| {cmp['split']} | {cmp['candidate']} | {cmp['reference']} | {cmp['accuracy_change_pp']:+.2f} | "
                f"{cmp['only_reference_correct']} | {cmp['only_candidate_correct']} | {cmp['mcnemar_exact_p']:.2g} |"
            )
    lines += ["", "Methods:", ""]
    seen = set()
    for row in results["rows"]:
        if row["method"] not in seen:
            seen.add(row["method"])
            lines.append(f"- `{row['method']}`: {row['description']}")
    return "\n".join(lines) + "\n"


def write_results(results: Dict, out_dir: Path, stem: str, title: str, comparisons_rows: Sequence[Dict] = ()) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shareable = {k: v for k, v in results.items() if k != "predictions"}
    shareable["comparisons"] = list(comparisons_rows)
    (out_dir / f"{stem}.json").write_text(json.dumps(shareable, indent=1, default=str) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(results_markdown(results, title, comparisons_rows), encoding="utf-8")
