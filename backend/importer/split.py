"""Split cases by date: the oldest to learn from, then validate, then test."""

from collections import Counter
from collections.abc import Sequence

from schema import Case

from importer.filters import case_order

STUDY_SIZE = 300


def assign(cases: Sequence[Case], size: int = STUDY_SIZE) -> bool:
    """Split the oldest `size` cases 50/25/25. Existing splits are never changed.

    Returns False, changing nothing, if any case already has a split.
    """
    if any(case.split for case in cases):
        return False
    chosen = sorted(cases, key=case_order)[:size]
    learn = len(chosen) // 2
    validate = len(chosen) // 4
    for position, case in enumerate(chosen):
        if position < learn:
            case.split = "learn"
        elif position < learn + validate:
            case.split = "validate"
        else:
            case.split = "test"
    return True


def counts(cases: Sequence[Case]) -> Counter[str]:
    return Counter(case.split or "none" for case in cases)
