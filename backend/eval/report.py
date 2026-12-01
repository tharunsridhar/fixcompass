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


def against_keywords(method: Mapping[str, float], keywords: Mapping[str, float]) -> dict[str, float]:
    """The score of a run measured against keyword search (BM25) on the same cases."""
    result = compare(keywords, method)
    better, worse = len(result.gained), len(result.lost)
    return {
        "cases": result.cases,
        "recall_at_5": result.average_b,
        "bm25_recall_at_5": result.average_a,
        "difference": result.average_b - result.average_a,
        "better": better,
        "worse": worse,
        "same": result.cases - better - worse,
    }


def against_keywords_text(method: str, score: Mapping[str, float]) -> str:
    lines = (
        f"Against keyword search (BM25) on the same cases: {score['cases']}",
        f"recall@5   {method}: {score['recall_at_5']:.2f}   bm25: {score['bm25_recall_at_5']:.2f}"
        f"   difference: {score['difference']:+.2f}",
        f"cases      better: {score['better']}   worse: {score['worse']}   same: {score['same']}",
    )
    return "\n".join(lines)
