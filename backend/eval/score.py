"""How much of the right answer a prediction found."""

from collections.abc import Iterable


def recall_at_k(predicted: Iterable[str], answer: Iterable[str], k: int = 5) -> float:
    """The share of answer files among the first k predicted paths, repeats removed."""
    expected = set(answer)
    if not expected:
        raise ValueError("The answer has no files, so there is nothing to score.")
    first = list(dict.fromkeys(predicted))[:k]
    return len(expected.intersection(first)) / len(expected)


def all_found(predicted: Iterable[str], answer: Iterable[str], k: int = 5) -> bool:
    return recall_at_k(predicted, answer, k) == 1.0
