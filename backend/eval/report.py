"""Compare the scores of two saved runs. No model is called."""

from collections.abc import Mapping
from dataclasses import dataclass


class ReportError(ValueError):
    """The two runs cannot be compared."""


@dataclass(frozen=True)
class Comparison:
    cases: int
    gained: list[str]
    lost: list[str]
    average_a: float
    average_b: float


def compare(first: Mapping[str, float], second: Mapping[str, float]) -> Comparison:
    """Count the cases whose recall at 5 went up or down from the first run to the second."""
    only_one = sorted(set(first) ^ set(second))
    if only_one:
        shown = ", ".join(only_one[:5])
        raise ReportError(f"{len(only_one)} cases have a score in only one of the runs, such as: {shown}")
    if not first:
        raise ReportError("The runs have no scored cases.")
    return Comparison(
        cases=len(first),
        gained=sorted(key for key in first if second[key] > first[key]),
        lost=sorted(key for key in first if second[key] < first[key]),
        average_a=sum(first.values()) / len(first),
        average_b=sum(second.values()) / len(second),
    )
