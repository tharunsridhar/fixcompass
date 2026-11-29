import json

import pytest
from eval import runs
from learner import reflect
from schema import Case


def test_rf_01_a_valid_rule():
    text = '{"trigger": ["history", " refresh "], "advice": "Check storage first."}'
    assert reflect.parse_rule(f"  {text}\n") == (["history", "refresh"], "Check storage first.")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        "null",
        '{"trigger": [], "advice": "a"}',
        '{"trigger": [""], "advice": "a"}',
        '{"trigger": "word", "advice": "a"}',
        '{"trigger": ["w"], "advice": ""}',
        '{"trigger": ["w"]}',
        '{"trigger": ["w"], "advice": "a", "more": 1}',
        'Here it is: {"trigger": ["w"], "advice": "a"}',
        '{"trigger": [1], "advice": "a"}',
    ],
)
def test_rf_02_anything_else_is_rejected(text):
    assert reflect.parse_rule(text) is None


def test_the_request_shows_the_miss():
    case = Case("o/n", 1, 2, "History lost", "body", "a" * 40, ["src/store.py"], "2026-05-01T00:00:00Z")
    result = runs.new_result(
        files=[{"rank": 1, "path": "src/view.py", "reason": "r"}],
        steps=[{"n": 1, "tool": "search_code", "arguments": {"query": "history"}, "ok": True}],
    )
    text = reflect.request_text(case, result)
    for part in ("History lost", "search_code", "src/view.py", "src/store.py"):
        assert part in text
    assert json.dumps({"query": "history"}) in text
