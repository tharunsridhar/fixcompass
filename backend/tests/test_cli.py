import json
from pathlib import Path

import cli
import config
import pytest
from eval import runner, runs
from importer.filters import write_jsonl
from schema import Case


def case(number, merged="2026-05-01T00:00:00Z", split="", sha="a" * 40):
    return Case(
        "owner/name", number, number, "History lost", "after refresh", sha, ["src/store.py"], merged, split
    )


@pytest.fixture
def project(tiny_repo):
    """A temporary working folder with a clone of the sample repository and three cases."""
    clone = config.REPOS_DIR / "owner__name"
    clone.parent.mkdir(parents=True)
    tiny_repo.path.rename(clone)
    cases = [
        case(2, "2026-05-09T00:00:00Z", sha=tiny_repo.old),
        case(1, "2026-05-02T00:00:00Z", sha=tiny_repo.old),
        case(3, "2026-05-20T00:00:00Z", sha=tiny_repo.old),
    ]
    write_jsonl(config.CASES_FILE, [item.to_dict() for item in cases])


def saved(run_id):
    return sorted(path.name for path in (config.RUNS_DIR / run_id).glob("*.json"))


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["fetch"],
        ["filter"],
        ["eval"],
        ["compare"],
        ["setup"],
        ["doctor"],
        ["usage"],
        ["providers"],
        ["models"],
        ["split"],
        ["learn"],
        ["rollback"],
        ["locate"],
        ["check-pr"],
    ],
)
def test_cli_01_help(command):
    with pytest.raises(SystemExit) as stop:
        cli.main([*command, "--help"])
    assert stop.value.code == 0


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["eval"],
        ["eval", "--method", "x"],
        ["fetch", "--nonsense"],
        ["eval", "--method", "bm25", "--limit", "0"],
    ],
)
def test_cli_02_wrong_arguments(command, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(command)
    assert stop.value.code != 0
    assert "usage" in capsys.readouterr().err


def test_cli_11_limit_takes_the_oldest(project):
    assert cli.main(["eval", "--method", "bm25", "--limit", "2", "--run-id", "two"]) == 0
    assert saved("two") == ["owner__name_1.json", "owner__name_2.json", "summary.json"]
    summary = json.loads((config.RUNS_DIR / "two" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["cases"], summary["recall_at_5"]) == (2, 1.0)


def test_cli_05_a_rerun_skips_finished_cases(project, capsys):
    cli.main(["eval", "--method", "bm25", "--limit", "1", "--run-id", "again"])
    cli.main(["eval", "--method", "bm25", "--limit", "2", "--run-id", "again"])
    assert "1/2 owner/name#1 already saved" in capsys.readouterr().out


def test_select_by_split():
    cases = [case(1, split="learn"), case(2, split="test"), case(3, split="test")]
    assert [item.pr_no for item in runner.select_cases(cases, "test", 1)] == [2]


def test_cli_13_compare(project, capsys):
    for run_id in ("a", "b"):
        cli.main(["eval", "--method", "bm25", "--run-id", run_id])
    assert cli.main(["compare", "a", "b"]) == 0
    assert "gained   0" in capsys.readouterr().out
    assert cli.main(["compare", "a", "missing"]) == 1
    assert "no saved run" in capsys.readouterr().err


@pytest.mark.parametrize("run_id", ["..", "../x", "a/b", "-x", ""])
def test_a_run_id_cannot_leave_the_runs_folder(run_id):
    with pytest.raises(runs.RunError):
        runs.run_folder(Path("runs"), run_id)


def test_eval_without_cases_says_what_to_do(capsys):
    assert cli.main(["eval", "--method", "bm25"]) == 1
    assert "Run filter first" in capsys.readouterr().err


def test_running_no_cases_gives_an_empty_summary(tmp_path):
    settings = {"method": "agent"}
    summary = runner.run_cases([], lambda item: {}, tmp_path / "none", settings, print)
    assert (summary["cases"], summary["recall_at_5"]) == (0, None)
