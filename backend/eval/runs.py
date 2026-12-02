"""Saved runs: one JSON file for each case, in a fixed format, plus a summary."""

import json
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.score import all_found, recall_at_k

SCHEMA_VERSION = 1
STATUSES = ("submitted", "step_limit", "invalid_submit", "refused", "provider_error")
SUMMARY_NAME = "summary.json"
# A run may only be continued with the same values for these.
SAME_ON_RESUME = (
    "method",
    "provider",
    "model",
    "prompt_version",
    "rule_set_version",
    "tool_mode",
    "baseline_version",
)


class RunError(ValueError):
    """A saved run cannot be used as asked."""


def new_run_id(kind: str) -> str:
    return f"{datetime.now():%Y-%m-%dT%H-%M-%S}_{kind}"


def run_folder(runs_dir: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", run_id):
        raise RunError(f"Not a run id: {run_id!r}. Use letters, digits, '-', '_' and '.'.")
    return Path(runs_dir) / run_id


def result_path(folder: Path, repo: str, number: int) -> Path:
    return folder / f"{repo.replace('/', '__')}_{number}.json"


def new_result(**values: Any) -> dict[str, Any]:
    """Every field of the output format, with empty values for the ones not given."""
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": "",
        "mode": "",
        "method": "agent",
        "repo": "",
        "issue": {"number": None, "title": ""},
        "pr_number": None,
        "base_sha": "",
        "provider": None,
        "model": None,
        "prompt_version": None,
        "rule_set_version": 0,
        "run_label": "",
        "status": "submitted",
        "files": [],
        "rules_applied": [],
        "steps": [],
        "tool_mode": None,
        "baseline_version": None,
        "answered_by": [],
        "issue_truncated": False,
        "usage": {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cached_replies": 0},
        "limits": [],
        "seconds": 0.0,
        "evaluation": None,
        "error": None,
    }
    unknown = set(values) - set(result)
    if unknown:
        raise RunError(f"Unknown result fields: {', '.join(sorted(unknown))}")
    result.update(values)
    return result


def evaluate(result: dict[str, Any], answer: Sequence[str], reason: str | None) -> None:
    """Add the comparison with the real fix. A case the filters reject is shown but not counted."""
    if not answer or result["status"] == "provider_error":
        return
    predicted = [item["path"] for item in result["files"]]
    result["evaluation"] = {
        "answer_files": list(answer),
        "found": [path for path in answer if path in predicted[:5]],
        "missed": [path for path in answer if path not in predicted[:5]],
        "recall_at_5": recall_at_k(predicted, answer),
        "all_found": all_found(predicted, answer),
        "counted_in_score": reason is None,
        "filter_reason": reason,
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    unfinished.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    unfinished.replace(path)


def read_result(path: Path) -> dict[str, Any] | None:
    """A saved result, or None if the file is missing or only partly written."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) and "status" in result else None


def load_results(folder: Path) -> list[dict[str, Any]]:
    if not folder.is_dir():
        raise RunError(f"There is no saved run in {folder}.")
    paths = sorted(path for path in folder.glob("*.json") if path.name != SUMMARY_NAME)
    return [result for path in paths if (result := read_result(path)) is not None]


def check_resume(results: Sequence[dict[str, Any]], settings: dict[str, Any]) -> None:
    for result in results:
        changed = [name for name in SAME_ON_RESUME if result.get(name) != settings.get(name)]
        if changed:
            details = ", ".join(
                f"{name}: saved {result.get(name)!r}, now {settings.get(name)!r}" for name in changed
            )
            raise RunError(f"This run id was used with other settings ({details}). Use a new --run-id.")


def case_key(repo: str, number: int) -> str:
    return f"{repo}#{number}"


def scores(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Recall at 5 of every counted case, by repository and pull request."""
    found = {}
    for result in results:
        checked = result.get("evaluation")
        if result["status"] != "provider_error" and checked and checked["counted_in_score"]:
            found[case_key(result["repo"], result["pr_number"])] = checked["recall_at_5"]
    return found


def summarize(method: str, results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counted = [
        result["evaluation"]
        for result in results
        if result["status"] != "provider_error"
        and result.get("evaluation")
        and result["evaluation"]["counted_in_score"]
    ]
    total = len(counted)
    return {
        "method": method,
        "cases": total,
        "recall_at_5": sum(item["recall_at_5"] for item in counted) / total if total else None,
        "all_found": sum(item["all_found"] for item in counted) / total if total else None,
        "step_limit": sum(result["status"] == "step_limit" for result in results),
        "errors": sum(result["status"] == "provider_error" for result in results),
        "tokens": sum(
            result["usage"]["input_tokens"] + result["usage"]["output_tokens"] for result in results
        ),
    }


def summary_table(summary: dict[str, Any]) -> str:
    def share(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    titles = (
        ("method", "<10"),
        ("cases", ">7"),
        ("recall@5", ">10"),
        ("all found", ">11"),
        ("step limit", ">12"),
        ("errors", ">8"),
        ("tokens", ">10"),
    )
    header = "".join(f"{title:{width}}" for title, width in titles)
    row = (
        f"{summary['method']:<10}{summary['cases']:>7}{share(summary['recall_at_5']):>10}"
        f"{share(summary['all_found']):>11}{summary['step_limit']:>12}{summary['errors']:>8}"
        f"{summary['tokens']:>10,}"
    )
    return f"{header}\n{row}"
