"""Registry of runnable methods."""

from __future__ import annotations

from typing import Callable, Dict, List

from .baselines.majority import MajorityBaseline
from .baselines.original import OriginalBaseline
from .baselines.reference_rules import ReferenceRuleSubset
from .decision import Method

BASELINES: Dict[str, Callable[[], Method]] = {
    "majority": MajorityBaseline,
    "original": OriginalBaseline,
    "reference": ReferenceRuleSubset,
}

CANDIDATES: Dict[str, Callable[[], Method]] = {}
ABLATIONS: Dict[str, Callable[[], Method]] = {}


def register_candidates() -> None:
    try:
        from .evidence.classifier import CANDIDATE_FACTORIES, ABLATION_FACTORIES
    except ImportError:
        return
    CANDIDATES.update(CANDIDATE_FACTORIES)
    ABLATIONS.update(ABLATION_FACTORIES)


def all_methods() -> Dict[str, Callable[[], Method]]:
    register_candidates()
    out: Dict[str, Callable[[], Method]] = {}
    out.update(BASELINES)
    out.update(CANDIDATES)
    out.update(ABLATIONS)
    return out


def default_method_names() -> List[str]:
    register_candidates()
    return list(BASELINES) + list(CANDIDATES)


def make(name: str) -> Method:
    methods = all_methods()
    if name not in methods:
        raise KeyError(f"unknown method {name!r}; choose from {sorted(methods)}")
    return methods[name]()
