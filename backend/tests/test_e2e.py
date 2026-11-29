"""Every step from fetching to learning, with fake GitHub pages and a fake model."""

import json

import cli
import config
from agent.providers import registry
from agent.providers.fake import FakeProvider, calls, says
from importer import github
from importer.filters import read_cases
from learner import reflect

ADVICE = "Look where the data is saved."


class Model(FakeProvider):
    """Finds the right file only when the learned advice is in its instructions."""

    def complete(self, system, history, tools):
        self.requests.append({"system": system})
        if system == reflect.SYSTEM:
            return says(json.dumps({"trigger": ["history"], "advice": ADVICE}))
        path = "src/store.py" if ADVICE in system else "src/view.py"
        return calls(("submit", {"files": [{"path": path, "reason": "r"}]}), prefix=str(len(self.requests)))


class Reply:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, nodes):
        self.nodes = nodes

    def json(self):
        search = {
            "issueCount": len(self.nodes),
            "nodes": self.nodes,
            "pageInfo": {"hasNextPage": False, "endCursor": None},
        }
        return {"data": {"search": search}}


def test_from_fetch_to_learned_rules(tiny_repo, make_pr, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    model = Model()
    monkeypatch.setattr(registry, "create", lambda selection: model)
    folder = config.REPOS_DIR / "owner__name"
    folder.parent.mkdir(parents=True)
    tiny_repo.path.rename(folder)

    pull_requests = []
    for number in range(1, 21):
        pr = make_pr(number=100 + number, mergedAt=f"2026-05-{number:02}T00:00:00Z")
        pr["mergeCommit"]["parents"]["nodes"][0]["oid"] = tiny_repo.old
        pr["closingIssuesReferences"]["nodes"][0].update(
            number=number, title=f"History {number} is lost", createdAt="2026-04-01T00:00:00Z"
        )
        pr["createdAt"] = "2026-04-02T00:00:00Z"
        pull_requests.append(pr)
    monkeypatch.setitem(github.fetch.__kwdefaults__, "post", lambda url, **request: Reply(pull_requests))

    def run(*command):
        assert cli.main(list(command)) == 0, capsys.readouterr().err

    run("fetch", "--repo", "owner/name", "--from", "2026-05-01", "--to", "2026-05-31")
    run("filter")
    run("split")
    assert [case.split for case in read_cases(config.CASES_FILE)] == (
        ["learn"] * 10 + ["validate"] * 5 + ["test"] * 5
    )
    run("eval", "--method", "bm25", "--split", "test", "--run-id", "keywords")
    run("eval", "--method", "agent", "--split", "test", "--run-id", "plain", "--yes")
    run("learn", "--limit", "2", "--yes")
    store = cli.rule_store()
    assert store.latest() == 1
    assert [rule.status for rule in store.load("all")] == ["active"]
    run("eval", "--method", "agent", "--split", "test", "--run-id", "ruled", "--rules", "1", "--yes")
    run("compare", "plain", "ruled")
    out = capsys.readouterr().out
    assert "gained   5" in out and "lost     0" in out
    run("rollback", "--to", "0")
    run("usage")
    assert "fake-model" in capsys.readouterr().out
