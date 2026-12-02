"""The baseline: keyword ranking saved in the same format as an agent run."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agent.prompts import issue_text
from importer.filters import is_answer
from schema import Case

from eval import bm25, runs

SETTINGS: dict[str, Any] = {
    "method": "bm25",
    "provider": None,
    "model": None,
    "prompt_version": None,
    "rule_set_version": 0,
    "tool_mode": None,
    # Change it whenever the ranking changes. 2: files that never count as answers are left out.
    "baseline_version": 2,
}


def predict(case: Case, repo_dir: Path, run_id: str, run_label: str = "") -> dict[str, Any]:
    started = time.monotonic()
    text, truncated = issue_text(case.title, case.body)
    # Ranked among the files that can count, so no place is spent on one that cannot.
    files = bm25.rank_files(repo_dir, case.base_sha, text, keep=is_answer)
    return runs.new_result(
        **SETTINGS,
        run_id=run_id,
        mode="eval",
        run_label=run_label,
        repo=case.repo,
        issue={"number": case.issue_no, "title": case.title},
        pr_number=case.pr_no,
        base_sha=case.base_sha,
        issue_truncated=truncated,
        files=[
            {"rank": rank, "path": path, "reason": "Shares words with the issue"}
            for rank, path in enumerate(files, start=1)
        ],
        seconds=round(time.monotonic() - started, 1),
    )


def scores(cases: Sequence[Case], repo_dir: Callable[[Case], Path]) -> dict[str, float]:
    """Recall at 5 of keyword search on these cases, keyed like the scores of a saved run."""
    results = []
    for case in cases:
        result = predict(case, repo_dir(case), "baseline")
        runs.evaluate(result, case.answer_files, None)
        results.append(result)
    return runs.scores(results)
