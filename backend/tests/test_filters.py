import json

import pytest
from importer.filters import (
    answer_files,
    exclusion_reason,
    names_file,
    read_cases,
    read_jsonl,
    run_filter,
    to_case,
    write_jsonl,
)


def files(*paths, kind="MODIFIED", more=False):
    return {
        "pageInfo": {"hasNextPage": more},
        "nodes": [{"path": path, "changeType": kind} for path in paths],
    }


def test_clean_case_is_kept(make_pr):
    assert exclusion_reason(make_pr()) is None


def test_not_one_issue(make_pr):
    assert exclusion_reason(make_pr(closingIssuesReferences={"nodes": []})) == "not_one_issue"


def test_incomplete_files(make_pr):
    assert exclusion_reason(make_pr(files=files("src/store.py", more=True))) == "incomplete_files"


def test_base_from_same_pull_request(make_pr):
    pr = make_pr()
    parent = pr["mergeCommit"]["parents"]["nodes"][0]
    parent["associatedPullRequests"]["nodes"] = [
        {"number": 15, "repository": {"nameWithOwner": "owner/name"}}
    ]
    assert exclusion_reason(pr) == "bad_base_commit"


def test_only_documents_changed(make_pr):
    assert exclusion_reason(make_pr(files=files("docs/guide.md"))) == "bad_answer_count"


def test_issue_names_the_file(make_pr):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"][0]["body"] = "STORE.PY is broken"
    assert exclusion_reason(pr) == "names_answer_file"


@pytest.mark.parametrize("body", ["test_store.py fails", "see datastore.py", "my-store.py"])
def test_part_of_a_longer_name_does_not_match(make_pr, body):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"][0]["body"] = body
    assert exclusion_reason(pr) is None


@pytest.mark.parametrize("body", ["The bug is in store.py.", "Look at `src/store.py`", "(store.py)"])
def test_whole_name_matches(make_pr, body):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"][0]["body"] = body
    assert exclusion_reason(pr) == "names_answer_file"


def test_issue_from_another_repository(make_pr):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"][0]["repository"] = {"nameWithOwner": "other/repo"}
    assert exclusion_reason(pr) == "not_one_issue"


def test_issue_edited_after_pull_request(make_pr):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"][0]["lastEditedAt"] = "2026-07-05T00:00:00Z"
    assert exclusion_reason(pr) == "issue_changed_after_pr"


def test_dropped_files(make_pr):
    pr = make_pr(
        files=files(
            "src/store.py",
            "tests/test_store.py",
            "src/__tests__/a.ts",
            "a.spec.ts",
            "test_a.py",
            "a_test.py",
            "a_test.go",
            "spec/a.rb",
            "README.md",
            "docs/a.py",
            "dist/a.js",
            "uv.lock",
            "package-lock.json",
        )
    )
    assert answer_files(pr) == ["src/store.py"]


def test_added_file_is_not_an_answer(make_pr):
    assert answer_files(make_pr(files=files("src/new.py", kind="ADDED"))) == []


def issue(pr):
    return pr["closingIssuesReferences"]["nodes"][0]


@pytest.mark.parametrize(
    "count, reason", [(1, None), (5, None), (0, "bad_answer_count"), (6, "bad_answer_count")]
)
def test_fil_08_one_to_five_answer_files(make_pr, count, reason):
    paths = [f"src/file{number}.py" for number in range(count)]
    assert exclusion_reason(make_pr(files=files(*paths))) == reason


def test_fil_07_the_first_reason_wins(make_pr):
    pr = make_pr(closingIssuesReferences={"nodes": []}, files=files("docs/a.md", more=True))
    assert exclusion_reason(pr) == "not_one_issue"
    assert exclusion_reason(make_pr(files=files("docs/a.md", more=True))) == "incomplete_files"


def test_two_issues_are_rejected(make_pr):
    pr = make_pr()
    pr["closingIssuesReferences"]["nodes"] *= 2
    assert exclusion_reason(pr) == "not_one_issue"


def test_fil_09_an_empty_issue_body(make_pr):
    pr = make_pr()
    issue(pr)["body"] = None
    assert exclusion_reason(pr) is None
    assert to_case(pr).body == ""


@pytest.mark.parametrize("commit", [None, {"oid": "b" * 40, "parents": {"nodes": []}}])
def test_fil_10_no_base_commit(make_pr, commit):
    assert exclusion_reason(make_pr(mergeCommit=commit)) == "bad_base_commit"


def test_a_base_from_another_pull_request_is_fine(make_pr):
    pr = make_pr()
    parent = pr["mergeCommit"]["parents"]["nodes"][0]
    parent["associatedPullRequests"]["nodes"] = [
        {"number": 14, "repository": {"nameWithOwner": "owner/name"}}
    ]
    assert exclusion_reason(pr) is None


def test_fil_11_issue_created_after_the_pull_request(make_pr):
    pr = make_pr()
    issue(pr)["createdAt"] = "2026-07-02T00:00:01Z"
    assert exclusion_reason(pr) == "issue_changed_after_pr"


@pytest.mark.parametrize("body", ["see src/store.py", "see store.py", "see SRC/Store.PY"])
def test_fil_12_path_or_name_in_any_case(make_pr, body):
    pr = make_pr()
    issue(pr)["body"] = body
    assert exclusion_reason(pr) == "names_answer_file"


def test_the_title_is_checked_too(make_pr):
    pr = make_pr()
    issue(pr)["title"] = "store.py crashes"
    assert exclusion_reason(pr) == "names_answer_file"


@pytest.mark.parametrize(
    "path", ["contest.py", "src/latest.py", "src/testing/a.py", "src/docs.py", "a.lock.py"]
)
def test_fil_13_near_misses_are_kept(make_pr, path):
    assert answer_files(make_pr(files=files(path))) == [path]


@pytest.mark.parametrize("path", ["test/a.py", "build/a.py", "a.mdx", "x.test.ts", "web/package-lock.json"])
def test_more_dropped_files(make_pr, path):
    assert answer_files(make_pr(files=files(path))) == []


@pytest.mark.parametrize("kind", ["RENAMED", "DELETED", "COPIED", "CHANGED"])
def test_fil_14_only_modified_files_are_answers(make_pr, kind):
    assert answer_files(make_pr(files=files("src/store.py", kind=kind))) == []


def test_fil_15_the_same_input_gives_the_same_output(make_pr):
    pr = make_pr()
    assert exclusion_reason(pr) == exclusion_reason(pr)
    assert to_case(pr) == to_case(pr)


@pytest.mark.parametrize(
    "body, named",
    [("test_core.py", False), ("my-core.py", False), ("see guardian/core.py", True), ("core.pyc", False)],
)
def test_fil_16_whole_names_only(body, named):
    assert names_file(body, "guardian/core.py") is named


def write_page(folder, *nodes, name="page"):
    folder.mkdir(exist_ok=True)
    reply = {"data": {"search": {"nodes": list(nodes)}}}
    (folder / f"{name}.json").write_text(json.dumps(reply), encoding="utf-8")


def test_run_filter_sorts_counts_and_skips_repeats(make_pr, tmp_path):
    newer = make_pr(number=2, mergedAt="2026-07-09T00:00:00Z")
    older = make_pr(number=3, mergedAt="2026-07-04T00:00:00Z")
    bad = make_pr(number=4, closingIssuesReferences={"nodes": []})
    write_page(tmp_path / "raw", newer, bad, name="a")
    write_page(tmp_path / "raw", older, newer, {}, name="b")
    cases, rejected = tmp_path / "cases.jsonl", tmp_path / "rejected.jsonl"
    total, counts = run_filter(tmp_path / "raw", cases, rejected)
    assert total == 2
    assert dict(counts) == {"not_one_issue": 1}
    assert [case.pr_no for case in read_cases(cases)] == [3, 2]
    assert read_jsonl(rejected) == [{"repo": "owner/name", "pr_no": 4, "reason": "not_one_issue"}]


def test_fil_19_a_rerun_keeps_the_splits(make_pr, tmp_path):
    first = make_pr(number=2)
    write_page(tmp_path / "raw", first)
    cases, rejected = tmp_path / "cases.jsonl", tmp_path / "rejected.jsonl"
    run_filter(tmp_path / "raw", cases, rejected)
    saved = read_cases(cases)
    saved[0].split = "learn"
    write_jsonl(cases, [case.to_dict() for case in saved])
    write_page(tmp_path / "raw", first, make_pr(number=3, mergedAt="2026-07-09T00:00:00Z"))
    run_filter(tmp_path / "raw", cases, rejected)
    assert [(case.pr_no, case.split) for case in read_cases(cases)] == [(2, "learn"), (3, "")]


def test_issue_text_with_unusual_line_breaks_survives(make_pr, tmp_path):
    pr = make_pr()
    issue(pr)["body"] = "one twothree"
    write_page(tmp_path / "raw", pr)
    cases = tmp_path / "cases.jsonl"
    run_filter(tmp_path / "raw", cases, tmp_path / "rejected.jsonl")
    assert read_cases(cases)[0].body == "one twothree"
