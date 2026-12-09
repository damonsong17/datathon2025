"""Scoring with Reject as the positive class."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional, Tuple


@dataclass
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else float("nan")

    @property
    def reject_recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def accept_false_rejection_rate(self) -> float:
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else float("nan")

    @property
    def reject_precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    def as_dict(self) -> Dict:
        out = asdict(self)
        out.update(
            n=self.n,
            accuracy=self.accuracy,
            accuracy_ci95=wilson_interval(self.tp + self.tn, self.n),
            reject_recall=self.reject_recall,
            accept_false_rejection_rate=self.accept_false_rejection_rate,
            reject_precision=self.reject_precision,
        )
        return out


def confusion(y_true: Dict[str, str], y_pred: Dict[str, str], ids: Iterable[str]) -> Confusion:
    tp = fp = tn = fn = 0
    for cid in ids:
        truth, pred = y_true[cid], y_pred[cid]
        if pred == "Reject":
            if truth == "Reject":
                tp += 1
            else:
                fp += 1
        else:
            if truth == "Reject":
                fn += 1
            else:
                tn += 1
    return Confusion(tp, fp, tn, fn)


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Optional[Tuple[float, float]]:
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def mcnemar_exact(only_a_correct: int, only_b_correct: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = only_a_correct + only_b_correct
    if n == 0:
        return 1.0
    k = min(only_a_correct, only_b_correct)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_comparison(
    y_true: Dict[str, str], pred_a: Dict[str, str], pred_b: Dict[str, str], ids: Iterable[str]
) -> Dict:
    ids = list(ids)
    a_only = sum(1 for c in ids if pred_a[c] == y_true[c] and pred_b[c] != y_true[c])
    b_only = sum(1 for c in ids if pred_b[c] == y_true[c] and pred_a[c] != y_true[c])
    acc_a = sum(1 for c in ids if pred_a[c] == y_true[c]) / len(ids)
    acc_b = sum(1 for c in ids if pred_b[c] == y_true[c]) / len(ids)
    return {
        "accuracy_change_pp": 100 * (acc_b - acc_a),
        "only_reference_correct": a_only,
        "only_candidate_correct": b_only,
        "mcnemar_exact_p": mcnemar_exact(a_only, b_only),
    }
