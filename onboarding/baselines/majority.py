"""Majority-class baseline fitted on the training labels."""

from __future__ import annotations

from collections import Counter
from typing import Dict

from ..data import ClientRecord
from ..decision import Decision, Method


class MajorityBaseline(Method):
    name = "majority"
    description = "Predicts the most frequent training label for every client."
    needs_fit = True

    def __init__(self) -> None:
        self.label = "Accept"

    def fit(self, records: Dict[str, ClientRecord], labels: Dict[str, str]) -> "MajorityBaseline":
        counts = Counter(labels.values())
        self.label = max(sorted(counts), key=lambda lab: counts[lab])
        return self

    def decide(self, record: ClientRecord) -> Decision:
        return Decision(label=self.label, status="default", decided_by="majority_class")
