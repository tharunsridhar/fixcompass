"""Run one method over many cases, saving each result so a stopped run can continue."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from importer.filters import case_order
from schema import Case

from eval import runs


def select_cases(cases: Sequence[Case], split: str | None = None, limit: int | None = None) -> list[Case]:
    """Cases of one split, oldest first, at most limit of them."""
    chosen = sorted((case for case in cases if split is None or case.split == split), key=case_order)
    return chosen if limit is None else chosen[:limit]


def unfinished(cases: Sequence[Case], folder: Path, settings: dict[str, Any]) -> int:
    """How many cases still need a run. Refuses a folder saved with other settings."""
    if folder.is_dir():
        runs.check_resume(runs.load_results(folder), settings)
    saved = (runs.read_result(runs.result_path(folder, case.repo, case.pr_no)) for case in cases)
    return sum(result is None or result["status"] == "provider_error" for result in saved)


def run_cases(
    cases: Sequence[Case],
    predict: Callable[[Case], dict[str, Any]],
    folder: Path,
    settings: dict[str, Any],
    report: Callable[[str], None],
) -> dict[str, Any]:
    """Predict every case not already saved in the folder, then write the summary."""
    if folder.is_dir():
        runs.check_resume(runs.load_results(folder), settings)
    results: list[dict[str, Any]] = []
    try:
        for position, case in enumerate(cases, start=1):
            path = runs.result_path(folder, case.repo, case.pr_no)
            result = runs.read_result(path)
            # A provider error is never scored, so that case is run again.
            if result is None or result["status"] == "provider_error":
                result = predict(case)
                runs.evaluate(result, case.answer_files, None)
                runs.write_json(path, result)
                report(f"{position}/{len(cases)} {case.repo}#{case.pr_no} {result['status']}")
            else:
                report(f"{position}/{len(cases)} {case.repo}#{case.pr_no} already saved")
            results.append(result)
    finally:
        # Written even when a limit or Ctrl+C stops the run, for the cases finished so far.
        if results:
            runs.write_json(folder / runs.SUMMARY_NAME, runs.summarize(settings["method"], results))
    return runs.summarize(settings["method"], results)
