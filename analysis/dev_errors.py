"""E13 development-set error analysis for a scored method (default: candidate).

Reads artifacts/decisions/<method>__<split>.jsonl written by the benchmark. Groups missed Rejects and
falsely rejected Accepts by failure mode, and reports both directions of the inconsistency
hypothesis: share of Accepts that carry any discrepancy, share of Rejects that carry none.
Writes aggregate counts to results/error_analysis_<method>_<split>.json (no client identifiers) and,
with --sample N, prints N local examples per group for reading.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def family(check: str) -> str:
    parts = check.replace("review:", "").split(".")
    return ".".join(parts[:2]) if parts[0] in ("complete", "vocabulary", "lookup", "identity", "internal", "contact", "plausibility") else ".".join(parts[:3])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="candidate")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    path = ROOT / "artifacts" / "decisions" / f"{args.method}__{args.split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    groups = defaultdict(list)
    direction = Counter()
    for r in rows:
        flagged = [e for e in r["evidence"] if e["outcome"] != "consistent"]
        direction[(r["truth"], "any discrepancy" if flagged else "no discrepancy")] += 1
        if r["truth"] == "Reject" and r["label"] == "Accept":
            mode = "missed: no evidence at all" if not flagged else f"missed: only non-decisive evidence ({family(flagged[0]['check'])})"
            groups[mode].append(r)
        elif r["truth"] == "Accept" and r["label"] == "Reject":
            groups[f"false rejection: {family(r['decided_by'])}"].append(r)
        elif r["status"] == "review":
            groups[f"review, correct ({r['truth']}): {family(r['decided_by'])}"].append(r)
    caught = Counter(family(r["decided_by"]) for r in rows if r["truth"] == "Reject" and r["label"] == "Reject")
    summary = {
        "method": args.method,
        "split": args.split,
        "n": len(rows),
        "hypothesis_both_directions": {f"{k[0]}|{k[1]}": v for k, v in sorted(direction.items())},
        "error_and_review_groups": {k: len(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))},
        "rejects_caught_by_first_decisive_family": dict(caught.most_common()),
    }
    out = ROOT / "results" / f"error_analysis_{args.method}_{args.split}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    rng = random.Random(5)
    for name, items in groups.items():
        for r in rng.sample(items, min(args.sample, len(items))):
            print(f"\n--- {name}: {r['client_id']} (truth {r['truth']}, predicted {r['label']}, status {r['status']})")
            for e in [e for e in r["evidence"] if e["outcome"] != "consistent"][:4]:
                print(f"    {e['outcome']}: {e['check']} | {[(s['field'], s.get('value')) for s in e['sources']]}")


if __name__ == "__main__":
    main()
