"""Command line entry point: python -m cli <command>."""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import config
import setup_wizard
import usage
from agent.llm import FatalError
from agent.providers import registry
from agent.providers.base import ProviderError
from agent.session import AgentSession
from eval import keyword, report, runner, runs, view
from importer import filters, github, split
from learner import learn, reflect
from learner.store import RuleStore
from schema import Case, Rule

LIMIT_EXIT = 3  # stopped by a usage limit; run the same command again later
SHORTEST_WAIT = 900  # seconds, starting value: how long --wait pauses at least


def say(message: str) -> None:
    print(message, flush=True)


def note(message: str) -> None:
    """Progress that must not mix with --json output."""
    print(message, file=sys.stderr, flush=True)


def rule_store() -> RuleStore:
    return RuleStore(config.RULES_FILE, config.RULE_SETS_FILE)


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


def read_case_file(name: str) -> list[Case]:
    path = Path(name)
    if not path.is_file():
        raise runs.RunError(f"There is no case file at {path}. Run filter first.")
    return filters.read_cases(path)


def repo_dir_for(repo: str, sha: str, tell: Callable[[str], None]) -> Path:
    folder = github.clone(repo, config.REPOS_DIR, report=tell)
    github.ensure_commit(folder, sha)
    return folder


def confirm(args: argparse.Namespace, session: AgentSession, cases: int) -> bool:
    """Show what the run is expected to use and ask before starting."""
    say(session.tracker.plan(cases))
    if args.yes:
        return True
    try:
        return input("Continue? [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def new_session(
    args: argparse.Namespace,
    run_id: str,
    rules: Sequence[Rule],
    version: int | str,
    tell: Callable[[str], None] = say,
) -> AgentSession:
    selection = registry.select(config.load(), args.provider, args.model)
    return AgentSession(
        selection,
        run_id,
        run_label=args.run_label,
        rules=rules,
        rule_set_version=version,
        report=tell,
    )


def predict_case(session: AgentSession, case: Case) -> dict[str, Any]:
    return session.run(
        mode="eval",
        repo=case.repo,
        repo_dir=repo_dir_for(case.repo, case.base_sha, say),
        issue_no=case.issue_no,
        pr_number=case.pr_no,
        title=case.title,
        body=case.body,
        base_sha=case.base_sha,
    )


def keep_trying(args: argparse.Namespace, work: Callable[[], Any]) -> Any:
    """Do the work. With --wait, sleep through a usage limit and carry on where it stopped."""
    while True:
        try:
            return work()
        except usage.LimitReached as error:
            if not args.wait:
                raise
            seconds = max(error.wait or 0, SHORTEST_WAIT)
            note(f"{error}\nWaiting {seconds / 60:.0f} minutes, then continuing. Ctrl+C stops.")
            time.sleep(seconds)


def run_eval(args: argparse.Namespace) -> int:
    cases = runner.select_cases(read_case_file(args.cases), args.split, args.limit)
    if not cases:
        raise runs.RunError("No cases to run. Check --split, and run split if you use it.")
    run_id = args.run_id or runs.new_run_id("eval")
    folder = runs.run_folder(config.RUNS_DIR, run_id)

    predict: Callable[[Case], dict[str, Any]]
    if args.method == "bm25":
        if args.rules != 0:
            raise runs.RunError("The keyword baseline uses no rules.")
        settings = keyword.SETTINGS

        def predict(case: Case) -> dict[str, Any]:
            repo_dir = repo_dir_for(case.repo, case.base_sha, say)
            return keyword.predict(case, repo_dir, run_id, args.run_label)

    else:
        session = new_session(args, run_id, rule_store().load(args.rules), args.rules)
        settings = session.settings
        waiting = runner.unfinished(cases, folder, settings)
        if waiting and not confirm(args, session, waiting):
            say("Nothing was run.")
            return 1

        def predict(case: Case) -> dict[str, Any]:
            return predict_case(session, case)

    try:
        summary = keep_trying(args, lambda: runner.run_cases(cases, predict, folder, settings, say))
    except usage.LimitReached as error:
        note(f"Stopped: {error}\nFinished cases are saved. Continue with: --run-id {run_id}")
        return LIMIT_EXIT
    say(f"\n{runs.summary_table(summary)}")
    if args.method != "bm25":
        score_against_keywords(cases, folder, summary)
    say(f"\nSaved in {folder}")
    return 0


def score_against_keywords(cases: Sequence[Case], folder: Path, summary: dict[str, Any]) -> None:
    """Run keyword search on the cases this run was scored on, then show and save the difference."""
    paths = (runs.result_path(folder, case.repo, case.pr_no) for case in cases)
    scored = runs.scores([result for path in paths if (result := runs.read_result(path))])
    if not scored:
        return
    note("Running keyword search (BM25) on the same cases. No model is used.")
    keywords = keyword.scores(
        [case for case in cases if runs.case_key(case.repo, case.pr_no) in scored],
        lambda case: repo_dir_for(case.repo, case.base_sha, say),
    )
    score = report.against_keywords(scored, keywords)
    say(f"\n{report.against_keywords_text(summary['method'], score)}")
    runs.write_json(folder / runs.SUMMARY_NAME, {**summary, "against_bm25": score})


def run_one(
    args: argparse.Namespace,
    session: AgentSession,
    *,
    answer: Sequence[str] = (),
    reason: str | None = None,
    **case: Any,
) -> int:
    """Run the agent on one issue, save the result and show it."""
    result = session.run(**case)
    runs.evaluate(result, answer, reason)
    folder = runs.run_folder(config.RUNS_DIR, session.run_id)
    number = case["pr_number"] or case["issue_no"]
    path = runs.result_path(folder, case["repo"], number)
    runs.write_json(path, result)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        say(f"\n{view.result_view(result)}\n\nSaved in {path}")
    return 1 if result["status"] == "provider_error" else 0


def run_check_pr(args: argparse.Namespace) -> int:
    tell = note if args.json else say
    token = config.load().github_token()
    pr = github.pull_request(args.repo, args.number, token, report=note)
    merged = bool(pr.get("mergedAt"))
    reason = filters.exclusion_reason(pr) if merged else "not_merged"
    base = filters.base_commit(pr) if merged else None
    answer = filters.answer_files(pr)
    tell(f"{args.repo}#{args.number}")
    tell(f"filters: {reason or 'clean'}")
    tell(f"base commit: {base or 'none'}")
    tell(f"answer files: {', '.join(answer) or 'none'}")
    if reason in ("not_merged", "not_one_issue") or (merged and base is None):
        tell(f"The agent is skipped because this pull request cannot be judged: {reason}.")
        return 0
    if not answer:
        tell("The agent is skipped because there are no answer files to find.")
        return 0
    if args.no_run:
        return 0
    run_id = args.run_id or runs.new_run_id("check-pr")
    session = new_session(args, run_id, rule_store().load(args.rules), args.rules, tell)
    if reason:
        tell("Running as a demo. It is not counted in any score.")
    case = filters.to_case(pr)
    return run_one(
        args,
        session,
        answer=answer,
        reason=reason,
        mode="check_pr",
        repo=case.repo,
        repo_dir=repo_dir_for(case.repo, case.base_sha, tell),
        issue_no=case.issue_no,
        pr_number=case.pr_no,
        title=case.title,
        body=case.body,
        base_sha=case.base_sha,
    )


def run_locate(args: argparse.Namespace) -> int:
    tell = note if args.json else say
    token = config.load().github_token()
    issue = github.issue(args.repo, args.issue, token, report=note)
    run_id = args.run_id or runs.new_run_id("locate")
    session = new_session(args, run_id, rule_store().load(args.rules), args.rules, tell)
    if issue["state"] == "CLOSED":
        tell("Warning: this issue is closed, so the code may already contain the fix.")
    folder = github.clone(args.repo, config.REPOS_DIR, report=tell)
    sha = github.newest_commit(folder)
    tell(f"using the newest commit of the default branch: {sha[:10]}")
    return run_one(
        args,
        session,
        mode="locate",
        repo=args.repo,
        repo_dir=folder,
        issue_no=args.issue,
        pr_number=None,
        title=issue["title"],
        body=issue["body"] or "",
        base_sha=sha,
    )


def run_split(args: argparse.Namespace) -> int:
    cases = read_case_file(args.cases)
    changed = split.assign(cases, args.size)
    if changed:
        filters.write_jsonl(Path(args.cases), (case.to_dict() for case in cases))
    else:
        say("The cases are already split. Nothing was changed.")
    for name, count in sorted(split.counts(cases).items()):
        say(f"{name}: {count}")
    if changed and len(cases) < args.size:
        say(f"Note: there are only {len(cases)} clean cases, fewer than {args.size}.")
    return 0


def run_learn(args: argparse.Namespace) -> int:
    cases = read_case_file(args.cases)
    store = rule_store()
    base = new_session(args, "learn", [], 0)
    waiting = min(args.limit, sum(case.split == "learn" for case in cases))
    if not confirm(args, base, waiting):
        say("Nothing was run.")
        return 1

    def run_cases(
        chosen: Sequence[Case], rules: Sequence[Rule], version: int | str, run_id: str
    ) -> list[dict[str, Any]]:
        session = new_session(args, run_id, rules, version)
        folder = runs.run_folder(config.RUNS_DIR, run_id)
        runner.run_cases(chosen, lambda case: predict_case(session, case), folder, session.settings, say)
        paths = (runs.result_path(folder, case.repo, case.pr_no) for case in chosen)
        return [result for path in paths if (result := runs.read_result(path))]

    before = len(store.rules())

    def decide() -> None:
        learn.learn(
            cases,
            store,
            run_cases,
            lambda case, result: reflect.propose(base.llm, case, result),
            base.selection.model,
            # Rules decided before a wait count towards the limit.
            limit=args.limit - (len(store.rules()) - before),
            report=say,
        )

    keep_trying(args, decide)
    decided = store.rules()[before:]
    accepted = sum(rule.status == "active" for rule in decided)
    say(f"{len(decided)} rules decided, {accepted} accepted. Latest rule set: {store.latest()}")
    return 0


def run_rollback(args: argparse.Namespace) -> int:
    version = rule_store().rollback(args.to)
    say(f"Rule set version {version} now holds the rules of version {args.to}.")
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


def run_providers(args: argparse.Namespace) -> int:
    for name, status in registry.key_status(config.load()):
        say(f"{name:<12}{status}")
    return 0


def run_models(args: argparse.Namespace) -> int:
    selection = registry.select(config.load(), args.provider, need_model=False)
    for name in registry.create(selection).list_models():
        say(name)
    return 0


def run_setup(args: argparse.Namespace) -> int:
    settings = config.load()
    setup_wizard.run_setup(settings.env_file, say=say)
    config.load.cache_clear()
    return 0 if setup_wizard.doctor(config.load(), say=say) else 1


def run_doctor(args: argparse.Namespace) -> int:
    return 0 if setup_wizard.doctor(config.load(), args.provider, args.model, say=say) else 1


def run_usage(args: argparse.Namespace) -> int:
    say(usage.table(config.USAGE_FILE, config.load()))
    return 0


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def rule_version(text: str) -> int | str:
    if text == "all":
        return text
    if not text.isdigit():
        raise argparse.ArgumentTypeError('must be a version number or "all"')
    return int(text)


def _model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", help="model provider; see: python -m cli providers")
    parser.add_argument("--model", help="model name")


def _run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", help="name of the run; reuse it to continue a run")
    parser.add_argument("--run-label", default="", help="separates repeats")
    parser.add_argument(
        "--rules", type=rule_version, default=0, help='rule set version or "all"; 0 means none'
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cli", description="FixCompass")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run: Callable[[argparse.Namespace], int], text: str) -> argparse.ArgumentParser:
        added = commands.add_parser(name, help=text)
        added.set_defaults(run=run)
        return added

    command("setup", run_setup, "choose a provider, key and model")
    _model_options(command("doctor", run_doctor, "check that your setup works"))
    command("usage", run_usage, "show what you have used today")
    command("providers", run_providers, "show which providers have a key")
    command("models", run_models, "list the models your provider offers").add_argument("--provider")

    fetch = command("fetch", run_fetch, "download fixed issues")
    fetch.add_argument("--repo", required=True, help="owner/name")
    fetch.add_argument("--from", dest="date_from", required=True, help="first merge day, YYYY-MM-DD")
    fetch.add_argument("--to", dest="date_to", required=True, help="last merge day, YYYY-MM-DD")
    command("filter", run_filter, "make clean cases and count rejections")

    locate = command("locate", run_locate, "name files for one issue, using the newest code")
    locate.add_argument("--repo", required=True, help="owner/name")
    locate.add_argument("--issue", required=True, type=positive, help="issue number")
    checking = command("check-pr", run_check_pr, "test the tool against one pull request")
    checking.add_argument("repo", help="owner/name")
    checking.add_argument("number", type=positive, help="pull request number")
    checking.add_argument("--no-run", action="store_true", help="show the filter verdict only")
    for added in (locate, checking):
        _model_options(added)
        _run_options(added)
        added.add_argument("--json", action="store_true", help="print the saved result as JSON")

    evaluating = command("eval", run_eval, "score a method on many cases")
    evaluating.add_argument("--method", required=True, choices=["bm25", "agent"])
    evaluating.add_argument("--cases", default=str(config.CASES_FILE), help="case file")
    evaluating.add_argument("--split", choices=["learn", "validate", "test"])
    evaluating.add_argument("--limit", type=positive, help="only the first N cases, oldest first")
    _run_options(evaluating)
    _model_options(evaluating)
    evaluating.add_argument("--yes", action="store_true", help="do not ask before running")
    evaluating.add_argument("--wait", action="store_true", help="wait through usage limits and continue")

    comparing = command("compare", run_compare, "compare the scores of two saved runs")
    comparing.add_argument("run_a", metavar="RUN_A")
    comparing.add_argument("run_b", metavar="RUN_B")

    splitting = command("split", run_split, "split cases by date")
    splitting.add_argument("--cases", default=str(config.CASES_FILE), help="case file")
    splitting.add_argument("--size", type=positive, default=split.STUDY_SIZE, help="size of the study")

    learning = command("learn", run_learn, "propose rules from misses and test them")
    learning.add_argument("--cases", default=str(config.CASES_FILE), help="case file")
    learning.add_argument("--limit", type=positive, default=10, help="most rules to decide on")
    learning.add_argument("--run-label", default="", help="separates repeats")
    _model_options(learning)
    learning.add_argument("--yes", action="store_true", help="do not ask before running")
    learning.add_argument("--wait", action="store_true", help="wait through usage limits and continue")

    rolling = command("rollback", run_rollback, "make a new rule set version from an older one")
    rolling.add_argument("--to", required=True, type=int, help="the version to copy")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except usage.LimitReached as error:
        note(f"Stopped: {error}\nWhat is finished stays saved.")
        return LIMIT_EXIT
    except (config.ConfigError, github.GitHubError, ProviderError, FatalError, ValueError, OSError) as error:
        note(f"Error: {error}")
        return 1
    except EOFError:
        note("Stopped: there is no more input. Settings are saved only when setup finishes.")
        return 1
    except KeyboardInterrupt:
        note("Stopped. Run the command again to continue.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
