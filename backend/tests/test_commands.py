"""The agent commands from input to saved result, with the fake model."""

import json

import cli
import config
import pytest
import setup_wizard
from agent import prompts
from agent.providers import registry
from agent.providers.base import ProviderError
from agent.providers.fake import FakeProvider, calls
from conftest import git
from importer import github
from importer.filters import read_cases, write_jsonl
from learner.gate import Decision
from schema import Case, Rule


def submit(path="src/store.py", number=1):
    return calls(("submit", {"files": [{"path": path, "reason": "Saves history"}]}), prefix=f"s{number}")


@pytest.fixture
def model(monkeypatch):
    """Use the fake model for every command, with replies added by the test."""
    provider = FakeProvider()
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(registry, "create", lambda selection: provider)
    return provider


def case(number, sha, split="", title=None):
    return Case(
        "owner/name",
        number,
        number,
        title or f"History {number} lost",
        "after refresh",
        sha,
        ["src/store.py"],
        f"2026-05-{number:02}T00:00:00Z",
        split,
    )


@pytest.fixture
def project(tiny_repo):
    """A temporary project folder: a clone of the sample repository and three cases."""
    folder = config.REPOS_DIR / "owner__name"
    folder.parent.mkdir(parents=True)
    tiny_repo.path.rename(folder)
    cases = [
        case(1, tiny_repo.old, "learn"),
        case(2, tiny_repo.old, "validate"),
        case(3, tiny_repo.old, "test"),
    ]
    write_jsonl(config.CASES_FILE, [item.to_dict() for item in cases])
    tiny_repo.path = folder
    return tiny_repo


def saved(run_id, number):
    path = config.RUNS_DIR / run_id / f"owner__name_{number}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(*extra):
    return cli.main(["eval", "--method", "agent", "--yes", *extra])


def test_eval_agent_saves_scores(project, model, capsys):
    model.replies = [submit(number=1), submit("src/view.py", 2), submit(number=3)]
    assert evaluate("--run-id", "a") == 0
    assert saved("a", 1)["evaluation"]["recall_at_5"] == 1.0
    assert saved("a", 2)["evaluation"]["recall_at_5"] == 0.0
    out = capsys.readouterr().out
    assert "Plan: 3 cases with fake / fake-model" in out and "agent" in out


def test_use_10_saying_no_runs_nothing(project, model, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda question: "n")
    assert cli.main(["eval", "--method", "agent", "--run-id", "no"]) == 1
    assert model.requests == [] and not (config.RUNS_DIR / "no").exists()


def test_cli_06_ctrl_c_keeps_finished_results(project, model):
    model.replies = [submit(), KeyboardInterrupt()]
    assert evaluate("--run-id", "stop") == 130
    assert saved("stop", 1)["status"] == "submitted"
    summary = json.loads((config.RUNS_DIR / "stop" / "summary.json").read_text(encoding="utf-8"))
    assert summary["cases"] == 1
    model.replies = [submit(number=2), submit(number=3)]
    assert evaluate("--run-id", "stop") == 0


def test_a_limit_stops_and_says_how_to_continue(project, model, monkeypatch, capsys):
    monkeypatch.setenv("LLM_REQUESTS_PER_DAY", "1")
    model.replies = [submit()]
    assert evaluate("--run-id", "limit") == cli.LIMIT_EXIT
    assert "--run-id limit" in capsys.readouterr().err
    assert saved("limit", 1)["status"] == "submitted"


@pytest.mark.parametrize("change", ["model", "prompt", "rules"])
def test_cli_07_a_run_id_with_other_settings_is_refused(project, model, monkeypatch, capsys, change):
    model.replies = [submit()]
    assert evaluate("--run-id", "same", "--limit", "1") == 0
    extra = []
    if change == "model":
        extra = ["--model", "another"]
    elif change == "prompt":
        monkeypatch.setattr(prompts, "PROMPT_VERSION", 99)
    else:
        extra = ["--rules", "all"]
    assert evaluate("--run-id", "same", *extra) == 1
    assert "other settings" in capsys.readouterr().err
    assert len(model.requests) == 1


def test_cli_08_split_label_and_rules(project, model):
    model.replies = [submit()]
    assert evaluate("--run-id", "v", "--split", "validate") == 0
    assert [path.name for path in (config.RUNS_DIR / "v").glob("owner*")] == ["owner__name_2.json"]
    model.replies = [submit()]
    assert evaluate("--run-id", "w", "--split", "validate", "--run-label", "again") == 0
    assert saved("w", 2)["run_label"] == "again" and len(model.requests) == 2
    model.replies = []
    assert evaluate("--run-id", "x", "--split", "validate") == 0
    assert saved("x", 2)["usage"]["cached_replies"] == 1


def add_rules():
    store = cli.rule_store()
    store.save_decision(
        Rule("r1", "owner/name", ["history"], "accepted advice", "owner/name#9"), Decision(True, "ok", 2)
    )
    store.save_decision(
        Rule("r2", "owner/name", ["refresh"], "rejected advice", "owner/name#8"), Decision(False, "no")
    )


@pytest.mark.parametrize("version, applied", [("0", []), ("1", ["r1"]), ("all", ["r1", "r2"])])
def test_cli_12_rule_versions(project, model, version, applied):
    add_rules()
    model.replies = [submit()]
    assert evaluate("--run-id", "r", "--limit", "1", "--rules", version) == 0
    result = saved("r", 1)
    assert result["rules_applied"] == applied
    assert result["rule_set_version"] == (version if version == "all" else int(version))
    assert ("rejected advice" in model.requests[0]["system"]) is (version == "all")


def test_an_unknown_rule_version(project, model, capsys):
    assert evaluate("--rules", "7") == 1
    assert "no rule set version 7" in capsys.readouterr().err


def test_cli_09_rollback(project, capsys):
    add_rules()
    assert cli.main(["rollback", "--to", "0"]) == 0
    assert cli.rule_store().load(2) == []
    assert cli.main(["rollback", "--to", "9"]) == 1
    assert "no rule set version 9" in capsys.readouterr().err


def test_split_command(project, capsys):
    cases = read_cases(config.CASES_FILE)
    for item in cases:
        item.split = ""
    write_jsonl(config.CASES_FILE, [item.to_dict() for item in cases])
    assert cli.main(["split", "--size", "2"]) == 0
    assert [item.split for item in read_cases(config.CASES_FILE)] == ["learn", "test", ""]
    assert cli.main(["split"]) == 0
    assert "already split" in capsys.readouterr().out


@pytest.fixture
def pull_request(monkeypatch, make_pr, project):
    """Make check-pr see one pull request, built on the sample repository."""
    monkeypatch.setenv("GITHUB_TOKEN", "TOKEN-MARKER")
    pr = make_pr()
    pr["mergeCommit"]["parents"]["nodes"][0]["oid"] = project.old
    monkeypatch.setattr(github, "pull_request", lambda repo, number, token, **options: pr)
    return pr


def check_pr(*extra):
    return cli.main(["check-pr", "owner/name", "15", "--run-id", "c", *extra])


def test_check_pr_scores_a_clean_case(pull_request, model, capsys):
    model.replies = [submit()]
    assert check_pr() == 0
    out = capsys.readouterr().out
    assert "filters: clean" in out and "recall@5  1.00" in out and "(counted)" in out
    assert saved("c", 15)["evaluation"]["counted_in_score"] is True


def test_cli_03_json_prints_only_json(pull_request, model, capsys):
    model.replies = [submit()]
    assert check_pr("--json") == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "submitted"
    assert "filters: clean" in captured.err
    assert "TOKEN-MARKER" not in captured.out + captured.err


def test_check_pr_runs_a_rejected_case_as_a_demo(pull_request, model, capsys):
    pull_request["closingIssuesReferences"]["nodes"][0]["body"] = "store.py is broken"
    model.replies = [submit()]
    assert check_pr() == 0
    assert "not counted: names_answer_file" in capsys.readouterr().out
    assert saved("c", 15)["evaluation"]["counted_in_score"] is False


@pytest.mark.parametrize(
    "change, word",
    [
        ({"mergedAt": None, "mergeCommit": None}, "not_merged"),
        ({"closingIssuesReferences": {"nodes": []}}, "not_one_issue"),
        ({"mergeCommit": None}, "bad_base_commit"),
        ({"files": {"pageInfo": {"hasNextPage": False}, "nodes": []}}, "no answer files"),
    ],
)
def test_cli_04_a_pull_request_that_cannot_be_judged(pull_request, model, capsys, change, word):
    pull_request.update(change)
    assert check_pr() == 0
    assert word in capsys.readouterr().out
    assert model.requests == []


def test_check_pr_can_show_the_verdict_only(pull_request, model):
    assert check_pr("--no-run") == 0
    assert model.requests == []


def test_cli_10_locate_fetches_first_and_warns_about_a_closed_issue(
    tiny_repo, tmp_path, model, monkeypatch, capsys
):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    github.clone("owner/name", config.REPOS_DIR, url=str(tiny_repo.path))
    (tiny_repo.path / "src" / "newest.py").write_text("history\n", encoding="utf-8")
    git(tiny_repo.path, "add", "-A")
    git(tiny_repo.path, "commit", "-q", "-m", "after the clone")
    newest = git(tiny_repo.path, "rev-parse", "HEAD")
    found = {"number": 12, "title": "History lost", "body": None, "state": "CLOSED"}
    monkeypatch.setattr(github, "issue", lambda repo, number, token, **options: found)
    model.replies = [submit("src/newest.py")]
    assert cli.main(["locate", "--repo", "owner/name", "--issue", "12", "--run-id", "l"]) == 0
    assert "may already contain the fix" in capsys.readouterr().out
    result = saved("l", 12)
    assert result["base_sha"] == newest and result["evaluation"] is None


def test_pull_request_and_issue_queries():
    sent = []

    class Reply:
        status_code, headers = 200, {}

        def __init__(self, kind):
            self.kind = kind

        def json(self):
            return {"data": {"repository": {self.kind: {"number": 1} if self.kind else None}}}

    def post(kind):
        def send(url, **request):
            sent.append(request["json"])
            return Reply(kind)

        return send

    assert github.pull_request("o/n", 1, "t", post=post("pullRequest")) == {"number": 1}
    query = sent[0]["query"]
    for part in ("closingIssuesReferences", "associatedPullRequests", "hasNextPage", "changeType"):
        assert part in query
    assert query.count("{") == query.count("}")
    assert github.issue("o/n", 1, "t", post=post("issue")) == {"number": 1}
    with pytest.raises(github.GitHubError, match="no issue number 5"):
        github.issue("o/n", 5, "t", post=post("other"))


def test_setup_with_input_that_ends_early_stops_cleanly(monkeypatch, capsys):
    def ended(question=""):
        raise EOFError

    monkeypatch.setitem(setup_wizard.run_setup.__kwdefaults__, "ask", ended)
    assert cli.main(["setup"]) == 1
    assert "no more input" in capsys.readouterr().err


@pytest.mark.parametrize("asked, slept", [(30, 900), (7_000, 7_000)])
def test_wait_sleeps_through_a_limit_and_finishes(project, model, monkeypatch, capsys, asked, slept):
    sleeps: list[float] = []
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)
    limit = ProviderError("limit on tokens per day (TPD)", 429, asked)
    model.replies = [submit(number=1), limit, submit(number=2), submit(number=3)]
    assert evaluate("--run-id", "wait", "--wait") == 0
    assert sleeps == [slept]
    assert [saved("wait", number)["status"] for number in (1, 2, 3)] == ["submitted"] * 3
    assert "then continuing" in capsys.readouterr().err
    assert len(model.requests) == 4


def test_without_wait_a_limit_still_stops(project, model, monkeypatch):
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: pytest.fail("slept"))
    model.replies = [ProviderError("limit on tokens per day (TPD)", 429, 30)]
    assert evaluate("--run-id", "stop-now") == cli.LIMIT_EXIT
