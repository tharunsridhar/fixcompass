"""The learning pass: misses on learn cases become rules, and validate cases decide which are kept."""

import re
from collections.abc import Callable, Sequence
from typing import Any

from eval import runs
from schema import Case, Rule

from learner.gate import MARGIN, Decision, decide, early_rejection, matches
from learner.store import RuleStore

# Runs the agent on cases with a rule set, saving into the named run, and returns the results.
RunCases = Callable[[Sequence[Case], Sequence[Rule], int | str, str], list[dict[str, Any]]]
Propose = Callable[[Case, dict[str, Any]], tuple[list[str], str] | None]


def run_name(prefix: str, model: str) -> str:
    return f"{prefix}-{re.sub(r'[^A-Za-z0-9_.-]+', '-', model)}"


def learn(
    cases: Sequence[Case],
    store: RuleStore,
    run_cases: RunCases,
    propose: Propose,
    model: str,
    *,
    limit: int,
    margin: int = MARGIN,
    report: Callable[[str], None] = lambda message: None,
) -> list[Decision]:
    """Decide on at most `limit` new rules. Test cases are never looked at."""
    usable = [case for case in cases if case.split in ("learn", "validate")]
    learn_cases = [case for case in usable if case.split == "learn"]
    validate = [case for case in usable if case.split == "validate"]
    if not learn_cases or not validate:
        raise ValueError("There are no learn or validate cases. Run split first.")
    decisions: list[Decision] = []
    tried = {rule.from_case for rule in store.rules()}

    for case in learn_cases:
        if len(decisions) >= limit:
            break
        key = f"{case.repo}#{case.pr_no}"
        if key in tried:
            continue
        version = store.latest()
        current = store.load(version)
        result = run_cases([case], current, version, run_name(f"learn-v{version}", model))[0]
        score = runs.scores([result]).get(key)
        if score is None:
            report(f"{key}: the run failed, so there is nothing to learn from yet")
            continue
        if score == 1.0:
            report(f"{key}: no miss to learn from")
            continue
        proposed = propose(case, result)
        if proposed is None:
            report(f"{key}: the model's rule was not readable")
            continue
        rule = Rule(store.next_id(), case.repo, proposed[0], proposed[1], key)
        matching = [
            item for item in validate if item.repo == rule.repo and matches(rule, item.title, item.body)
        ]
        reason = early_rejection(rule, store.rules(), usable, matching)
        if reason:
            decision = Decision(False, reason)
        else:
            before = run_cases(matching, current, version, run_name(f"validate-v{version}", model))
            after = run_cases(
                matching, [*current, rule], f"{version}+{rule.id}", run_name(f"candidate-{rule.id}", model)
            )
            decision = decide(runs.scores(before), runs.scores(after), margin)
        store.save_decision(rule, decision)
        decisions.append(decision)
        verdict = "accepted" if decision.accepted else "rejected"
        report(f"{key}: {rule.id} {verdict} ({decision.reason})")
    return decisions
