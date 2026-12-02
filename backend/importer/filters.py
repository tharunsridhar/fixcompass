"""Decide which pull requests make clean test cases. No network: one pull request node in, a verdict out."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from schema import Case

MAX_ANSWER_FILES = 5
DROPPED_FOLDERS = {"test", "tests", "__tests__", "spec", "docs", "dist", "build"}
DROPPED_ENDINGS = ("_test.py", "_test.go", ".md", ".mdx", ".lock")
REASONS = (
    "not_one_issue",
    "incomplete_files",
    "bad_base_commit",
    "bad_answer_count",
    "names_answer_file",
    "issue_changed_after_pr",
)


def is_answer(path: str) -> bool:
    """Whether a file can count as an answer. Tests, documents, lock files and built files never do."""
    *folders, name = path.split("/")
    return not (
        DROPPED_FOLDERS.intersection(folders)
        or name.startswith("test_")
        or name.endswith(DROPPED_ENDINGS)
        or ".test." in name
        or ".spec." in name
        or name == "package-lock.json"
    )


def answer_files(pr: dict[str, Any]) -> list[str]:
    """The files a good prediction should name: modified, and not tests, documents or built files."""
    nodes = (pr.get("files") or {}).get("nodes") or []
    return [node["path"] for node in nodes if node["changeType"] == "MODIFIED" and is_answer(node["path"])]


def issue_of(pr: dict[str, Any]) -> dict[str, Any] | None:
    """The single issue the pull request closes, in the same repository, or None."""
    issues = (pr.get("closingIssuesReferences") or {}).get("nodes") or []
    if len(issues) != 1:
        return None
    if issues[0]["repository"]["nameWithOwner"] != pr["repository"]["nameWithOwner"]:
        return None
    return issues[0]


def base_commit(pr: dict[str, Any]) -> str | None:
    """The first parent of the merge commit, unless it already holds part of this pull request."""
    parents = ((pr.get("mergeCommit") or {}).get("parents") or {}).get("nodes") or []
    if not parents:
        return None
    for other in (parents[0].get("associatedPullRequests") or {}).get("nodes") or []:
        same_repo = other["repository"]["nameWithOwner"] == pr["repository"]["nameWithOwner"]
        if same_repo and other["number"] == pr["number"]:
            return None
    return parents[0]["oid"]


def names_file(text: str, path: str) -> bool:
    """True if the text holds the path or the file name as a whole name, ignoring case."""
    text = text.lower()
    for name in (path.lower(), path.split("/")[-1].lower()):
        if re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text):
            return True
    return False


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def exclusion_reason(pr: dict[str, Any]) -> str | None:
    """The first reason this pull request is not a clean case, or None if it is clean."""
    issue = issue_of(pr)
    if issue is None:
        return "not_one_issue"
    if pr["files"]["pageInfo"]["hasNextPage"]:
        return "incomplete_files"
    if base_commit(pr) is None:
        return "bad_base_commit"
    files = answer_files(pr)
    if not 1 <= len(files) <= MAX_ANSWER_FILES:
        return "bad_answer_count"
    text = f"{issue['title']}\n{issue['body'] or ''}"
    if any(names_file(text, path) for path in files):
        return "names_answer_file"
    opened = _time(pr["createdAt"])
    changed = [issue["createdAt"], issue.get("lastEditedAt")]
    if any(value and _time(value) > opened for value in changed):
        return "issue_changed_after_pr"
    return None


def to_case(pr: dict[str, Any]) -> Case:
    """Make a case from a pull request that has one issue and a base commit."""
    issue, base = issue_of(pr), base_commit(pr)
    if issue is None or base is None:
        raise ValueError("A case needs exactly one issue and a base commit.")
    return Case(
        repo=pr["repository"]["nameWithOwner"],
        issue_no=issue["number"],
        pr_no=pr["number"],
        title=issue["title"],
        body=issue["body"] or "",
        base_sha=base,
        answer_files=answer_files(pr),
        merged_at=pr["mergedAt"],
    )


def case_order(case: Case) -> tuple[str, str, int]:
    """Oldest merge first. Ties are broken by repository, then pull request number."""
    return case.merged_at, case.repo, case.pr_no


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    # Split on newlines only: issue text may hold other characters that also end a line.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    with unfinished.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    unfinished.replace(path)


def read_cases(path: Path) -> list[Case]:
    return [Case.from_dict(row) for row in read_jsonl(path)]


def saved_pull_requests(raw_dir: Path) -> list[dict[str, Any]]:
    """Every pull request in the saved pages, once each."""
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for page in sorted(Path(raw_dir).glob("*.json")):
        reply = json.loads(page.read_text(encoding="utf-8"))
        for node in reply["data"]["search"]["nodes"]:
            if node:
                found[node["repository"]["nameWithOwner"], node["number"]] = node
    return list(found.values())


def run_filter(raw_dir: Path, cases_path: Path, rejected_path: Path) -> tuple[int, Counter[str]]:
    """Write clean cases and rejections. Splits saved earlier are kept."""
    splits = {(case.repo, case.pr_no): case.split for case in read_cases(cases_path)}
    cases: list[Case] = []
    rejected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for pr in saved_pull_requests(raw_dir):
        reason = exclusion_reason(pr)
        if reason is None:
            case = to_case(pr)
            case.split = splits.get((case.repo, case.pr_no), "")
            cases.append(case)
        else:
            counts[reason] += 1
            repo = pr["repository"]["nameWithOwner"]
            rejected.append({"repo": repo, "pr_no": pr["number"], "reason": reason})
    cases.sort(key=case_order)
    rejected.sort(key=lambda row: (row["repo"], row["pr_no"]))
    write_jsonl(cases_path, (case.to_dict() for case in cases))
    write_jsonl(rejected_path, rejected)
    return len(cases), counts
