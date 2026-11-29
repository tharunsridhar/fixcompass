import json

import pytest
from schema import Case, FileChoice, Prediction, Rule, SchemaError


def case(**changes):
    values = {
        "repo": "owner/name",
        "issue_no": 12,
        "pr_no": 15,
        "title": "History lost",
        "body": "It disappears after refresh",
        "base_sha": "a" * 40,
        "answer_files": ["src/store.py"],
        "merged_at": "2026-07-03T00:00:00Z",
    }
    return Case(**{**values, **changes})


def rule(**changes):
    values = {
        "id": "r1",
        "repo": "owner/name",
        "trigger": ["history", "refresh"],
        "advice": "Check the storage layer first.",
        "from_case": "owner/name#12",
    }
    return Rule(**{**values, **changes})


def prediction():
    return Prediction(
        files=[FileChoice("src/store.py", "Saves the chat history")],
        status="submitted",
        steps=[{"n": 1, "tool": "search_code", "arguments": {"query": "history"}, "ok": True}],
        usage={"requests": 6, "input_tokens": 21000, "output_tokens": 900},
        seconds=41.2,
    )


@pytest.mark.parametrize("item", [case(), case(split="learn"), rule(), prediction()])
def test_sch_01_json_and_back_is_identical(item):
    line = json.dumps(item.to_dict())
    assert "\n" not in line
    assert type(item).from_dict(json.loads(line)) == item


@pytest.mark.parametrize(
    "item, name",
    [(case(), "base_sha"), (case(), "split"), (rule(), "advice"), (prediction(), "files")],
)
def test_sch_02_missing_field_is_named(item, name):
    data = item.to_dict()
    del data[name]
    with pytest.raises(SchemaError, match=f"missing: {name}"):
        type(item).from_dict(data)


def test_sch_02_missing_field_inside_a_file_choice():
    data = prediction().to_dict()
    del data["files"][0]["reason"]
    with pytest.raises(SchemaError, match="missing: reason"):
        Prediction.from_dict(data)


def test_unknown_field_is_named():
    with pytest.raises(SchemaError, match="unknown fields: colour"):
        Case.from_dict({**case().to_dict(), "colour": "red"})


def test_sch_03_other_languages_and_emoji_are_kept():
    original = case(title="历史记录丢失 🐛", body="Не работает после обновления. தமிழ்")
    line = json.dumps(original.to_dict(), ensure_ascii=False)
    assert Case.from_dict(json.loads(line.encode("utf-8"))) == original


def test_a_new_case_has_no_split():
    assert case().split == ""


def test_unknown_rule_status_is_rejected():
    with pytest.raises(SchemaError, match="status"):
        rule(status="maybe")
