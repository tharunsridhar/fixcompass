import pytest
from eval import report


def test_rep_01_gained_lost_and_average():
    before = {"a": 0.0, "b": 1.0, "c": 0.5, "d": 0.5}
    after = {"a": 0.5, "b": 0.0, "c": 0.5, "d": 1.0}
    result = report.compare(before, after)
    assert (result.gained, result.lost, result.cases) == (["a", "d"], ["b"], 4)
    assert (result.average_a, result.average_b) == (0.5, 0.5)


@pytest.mark.parametrize("before, after", [({"a": 1.0}, {}), ({"a": 1.0}, {"a": 1.0, "b": 0.0})])
def test_rep_02_a_case_missing_from_one_side(before, after):
    with pytest.raises(report.ReportError, match="only one of the runs"):
        report.compare(before, after)


def test_nothing_to_compare():
    with pytest.raises(report.ReportError, match="no scored cases"):
        report.compare({}, {})
