"""The phase 9 table: saved copies of 23 public pull requests."""

import json
from pathlib import Path

import pytest
from importer.filters import answer_files, base_commit, exclusion_reason

FOLDER = Path(__file__).parent / "fixtures" / "prs"
EXPECTED = json.loads((FOLDER / "expected.json").read_text(encoding="utf-8"))


def load(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def test_all_23_are_saved():
    assert len(EXPECTED) == 23


@pytest.mark.parametrize("name, reason", EXPECTED.items())
def test_saved_pull_request(name, reason):
    pr = load(name)
    assert exclusion_reason(pr) == reason
    assert base_commit(pr) is not None
    if reason is None:
        assert 1 <= len(answer_files(pr)) <= 5
