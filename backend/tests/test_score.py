import pytest
from eval.score import all_found, recall_at_k
from hypothesis import given
from hypothesis import strategies as st


@pytest.mark.parametrize(
    "predicted, answer, expected",
    [
        (["a"], ["a"], 1.0),
        (["a"], ["a", "b"], 0.5),
        ([], ["a"], 0.0),
        (["a", "a"], ["a", "b"], 0.5),
        (["1", "2", "3", "4", "5", "a"], ["a"], 0.0),
        (["x", "x", "x", "x", "x", "a"], ["a"], 1.0),
    ],
)
def test_recall(predicted, answer, expected):
    assert recall_at_k(predicted, answer) == expected


def test_empty_answer_is_an_error():
    with pytest.raises(ValueError):
        recall_at_k(["a"], [])


def test_all_found():
    assert all_found(["b", "a"], ["a", "b"])
    assert not all_found(["a"], ["a", "b"])


paths = st.text(min_size=1, max_size=5)


@given(st.lists(paths, max_size=20), st.lists(paths, min_size=1, max_size=5, unique=True))
def test_score_stays_between_0_and_1(predicted, answer):
    assert 0.0 <= recall_at_k(predicted, answer) <= 1.0


def test_a_repeat_does_not_take_a_second_place():
    assert recall_at_k(["x", "x", "y", "a"], ["a"], k=3) == 1.0
