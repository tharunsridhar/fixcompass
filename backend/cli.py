"""Command line entry point: python -m cli <command>."""

import argparse
import sys
from collections.abc import Sequence

import config
from importer import filters, github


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (config.ConfigError, github.GitHubError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. Run the command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
