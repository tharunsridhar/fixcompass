"""Command line entry point: python -m cli <command>."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import config
from eval import keyword, report, runner, runs
from importer import filters, github
from schema import Case


def say(message: str) -> None:
    print(message, flush=True)


def run_fetch(args: argparse.Namespace) -> int:
    total = github.fetch(args.repo, args.date_from, args.date_to, config.RAW_DIR, report=say)
    say(f"{total} pull requests saved in {config.RAW_DIR}")
    return 0


def run_filter(args: argparse.Namespace) -> int:
    clean, counts = filters.run_filter(config.RAW_DIR, config.CASES_FILE, config.REJECTED_FILE)
    if not clean and not counts:
        say(f"No pull requests found in {config.RAW_DIR}. Run fetch first.")
        return 1
    say(f"clean cases: {clean} (saved in {config.CASES_FILE})")
    for reason in filters.REASONS:
        say(f"{reason}: {counts[reason]}")
    return 0


def repo_dir_for(case: Case) -> Path:
    folder = github.clone(case.repo, config.REPOS_DIR, report=say)
    github.ensure_commit(folder, case.base_sha)
    return folder


def chosen_cases(args: argparse.Namespace) -> list[Case]:
    path = Path(args.cases)
    if not path.is_file():
        raise runs.RunError(f"There is no case file at {path}. Run filter first.")
    cases = runner.select_cases(filters.read_cases(path), args.split, args.limit)
    if not cases:
        raise runs.RunError("No cases to run. Check --split, and run split if you use it.")
    return cases


def run_eval(args: argparse.Namespace) -> int:
    cases = chosen_cases(args)
    run_id = args.run_id or runs.new_run_id("eval")
    folder = runs.run_folder(config.RUNS_DIR, run_id)

    def predict(case: Case) -> dict[str, Any]:
        return keyword.predict(case, repo_dir_for(case), run_id, args.run_label)

    summary = runner.run_cases(cases, predict, folder, keyword.SETTINGS, say)
    say(f"\n{runs.summary_table(summary)}\n\nSaved in {folder}")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    first, second = (
        runs.scores(runs.load_results(runs.run_folder(config.RUNS_DIR, run_id)))
        for run_id in (args.run_a, args.run_b)
    )
    result = report.compare(first, second)
    say(f"cases    {result.cases}")
    say(f"gained   {len(result.gained)}")
    say(f"lost     {len(result.lost)}")
    say(f"average recall@5   {args.run_a}: {result.average_a:.3f}   {args.run_b}: {result.average_b:.3f}")
    for label, keys in (("gained", result.gained), ("lost", result.lost)):
        for key in keys:
            say(f"  {label}  {key}")
    return 0


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cli", description="FixCompass")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download fixed issues")
    fetch.add_argument("--repo", required=True, help="owner/name")
    fetch.add_argument("--from", dest="date_from", required=True, help="first merge day, YYYY-MM-DD")
    fetch.add_argument("--to", dest="date_to", required=True, help="last merge day, YYYY-MM-DD")
    fetch.set_defaults(run=run_fetch)

    filtering = commands.add_parser("filter", help="make clean cases and count rejections")
    filtering.set_defaults(run=run_filter)

    evaluating = commands.add_parser("eval", help="score a method on many cases")
    evaluating.add_argument("--method", required=True, choices=["bm25"])
    evaluating.add_argument("--cases", default=str(config.CASES_FILE), help="case file")
    evaluating.add_argument("--split", choices=["learn", "validate", "test"])
    evaluating.add_argument("--limit", type=positive, help="only the first N cases, oldest first")
    evaluating.add_argument("--run-id", help="name of the run; reuse it to continue a run")
    evaluating.add_argument("--run-label", default="", help="separates repeats")
    evaluating.set_defaults(run=run_eval)

    comparing = commands.add_parser("compare", help="compare the scores of two saved runs")
    comparing.add_argument("run_a", metavar="RUN_A")
    comparing.add_argument("run_b", metavar="RUN_B")
    comparing.set_defaults(run=run_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (config.ConfigError, github.GitHubError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. Run the command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
