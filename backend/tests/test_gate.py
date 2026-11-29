import pytest
from eval import runs
from learner import gate, learn
from learner.store import RuleStore, StoreError
from schema import Case, Rule


def rule(advice="Check the storage layer first.", trigger=("history",), name="r1"):
    return Rule(name, "o/n", list(trigger), advice, "o/n#1")


def case(number, split="validate", title="History lost", path="src/store.py"):
    return Case(
        "o/n", number, number, title, "body", "a" * 40, [path], f"2026-05-{number:02}T00:00:00Z", split
    )


def test_gt_01_whole_word_in_any_case():
    assert gate.matches(rule(), "HISTORY is lost", "")
    assert gate.matches(rule(), "x", "the history.")
    assert not gate.matches(rule(), "prehistory and histories", "")


def scores(*values):
    return {f"o/n#{number}": value for number, value in enumerate(values)}


def test_gt_02_the_margin():
    before = scores(0, 0, 0, 1)
    assert gate.decide(before, scores(1, 1, 0, 1)).accepted
    assert not gate.decide(before, scores(1, 0, 0, 1)).accepted
    assert not gate.decide(before, scores(1, 1, 0, 0)).accepted


def test_gt_10_any_rise_counts():
    decision = gate.decide(scores(1 / 3, 0), scores(2 / 3, 0.5))
    assert (decision.gained, decision.lost, decision.accepted) == (2, 0, True)


@pytest.mark.parametrize("before, after", [(scores(1), {}), ({}, {}), (scores(1), scores(1, 1))])
def test_gt_05_a_missing_score_is_an_error(before, after):
    with pytest.raises(gate.GateError):
        gate.decide(before, after)


def matching(count=5):
    return [case(number) for number in range(1, count + 1)]


@pytest.mark.parametrize(
    "proposed, reason",
    [
        (rule("check the STORAGE layer, first", name="r2"), "duplicate"),
        (rule("Look at what fixed #12.", name="r2"), "issue number"),
        (rule("See issue 12 for the pattern.", name="r2"), "issue number"),
        (rule("Open store.py first.", name="r2"), "answer file"),
        (rule("Open src/store.py first.", name="r2"), "answer file"),
        (rule("Another idea.", trigger=("store.py",), name="r2"), "answer file"),
    ],
)
def test_gt_03_rejected_before_any_call(proposed, reason):
    found = gate.early_rejection(proposed, [rule()], matching(), matching())
    assert found and reason in found


def test_gt_04_too_few_matching_cases():
    new = rule("Another idea.", name="r2")
    assert "fewer than 5" in str(gate.early_rejection(new, [], matching(4), matching(4)))
    assert gate.early_rejection(new, [], matching(5), matching(5)) is None


def store(tmp_path):
    return RuleStore(tmp_path / "rules.jsonl", tmp_path / "rule_sets.jsonl")


def test_gt_06_07_08_versions(tmp_path):
    saved = store(tmp_path)
    assert saved.latest() == 0 and saved.load(0) == []
    assert saved.save_decision(rule(), gate.Decision(True, "ok", 3, 0)) == 1
    assert saved.save_decision(rule("Two.", name="r2"), gate.Decision(False, "no", 0, 0)) == 1
    assert saved.save_decision(rule("Three.", name="r3"), gate.Decision(True, "ok", 2, 0)) == 2
    assert [item.id for item in saved.load(1)] == ["r1"]
    assert [item.id for item in saved.load(2)] == ["r1", "r3"]
    assert [item.status for item in saved.load("all")] == ["active", "rejected", "active"]
    assert saved.decisions()[1]["reason"] == "no"
    assert saved.rollback(1) == 3
    assert saved.load(3) == saved.load(1) and len(saved.load(2)) == 2
    with pytest.raises(StoreError, match="no rule set version 9"):
        saved.rollback(9)
    with pytest.raises(StoreError):
        saved.load(9)


def run_learning(tmp_path, cases, with_rule, proposal=(["history"], "Check storage first."), limit=10):
    """Run learn with scripted scores: every case misses, and a candidate rule scores with_rule."""
    asked = []

    def run_cases(chosen, rules, version, run_id):
        asked.append((run_id.split("-")[0], [item.pr_no for item in chosen]))
        results = []
        for item in chosen:
            value = with_rule if isinstance(version, str) else 0.0
            result = runs.new_result(repo=item.repo, pr_number=item.pr_no)
            result["evaluation"] = {"recall_at_5": value, "counted_in_score": True}
            results.append(result)
        return results

    saved = store(tmp_path)
    decisions = learn.learn(cases, saved, run_cases, lambda item, result: proposal, "m/x", limit=limit)
    return saved, decisions, asked


def study():
    return (
        [case(1, "learn"), case(2, "learn")]
        + [case(number) for number in range(3, 9)]
        + [case(20, "test"), case(21, "")]
    )


def test_a_rule_that_helps_is_accepted_and_one_duplicate_is_not(tmp_path):
    saved, decisions, asked = run_learning(tmp_path, study(), with_rule=1.0)
    assert [decision.accepted for decision in decisions] == [True, False]
    assert "duplicate" in decisions[1].reason
    assert saved.latest() == 1 and len(saved.load("all")) == 2


def test_gt_09_learning_never_reads_test_cases(tmp_path):
    _, _, asked = run_learning(tmp_path, study(), with_rule=1.0)
    used = {number for _, numbers in asked for number in numbers}
    assert used <= set(range(1, 9))


def test_a_rule_that_does_not_help_is_rejected(tmp_path):
    saved, decisions, _ = run_learning(tmp_path, study(), with_rule=0.0, limit=1)
    assert [decision.accepted for decision in decisions] == [False]
    assert saved.latest() == 0 and saved.rules()[0].status == "rejected"


def test_a_case_already_used_is_not_tried_again(tmp_path):
    run_learning(tmp_path, study(), with_rule=0.0, limit=1)
    saved, decisions, _ = run_learning(tmp_path, study(), with_rule=0.0, limit=1)
    assert [item.from_case for item in saved.rules()] == ["o/n#1", "o/n#2"]


def test_an_unreadable_rule_is_not_saved(tmp_path):
    saved, decisions, _ = run_learning(tmp_path, study(), with_rule=1.0, proposal=None)
    assert decisions == [] and saved.rules() == []


def test_learning_needs_a_split(tmp_path):
    with pytest.raises(ValueError, match="Run split first"):
        run_learning(tmp_path, [case(1, "")], with_rule=1.0)


def test_a_failed_run_is_not_learned_from(tmp_path):
    said: list[str] = []

    def run_cases(chosen, rules, version, run_id):
        return [
            runs.new_result(repo=item.repo, pr_number=item.pr_no, status="provider_error") for item in chosen
        ]

    decisions = learn.learn(
        study(), store(tmp_path), run_cases, lambda item, result: None, "m", limit=1, report=said.append
    )
    assert decisions == [] and "run failed" in said[0]
