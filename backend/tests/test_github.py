import json
from datetime import UTC, datetime

import cli
import pytest
import requests
from importer import github

NOW = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)


def reply(nodes=(), count=None, cursor=None):
    search = {
        "issueCount": len(nodes) if count is None else count,
        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
        "nodes": list(nodes),
    }
    return {"data": {"search": search}}


class Response:
    def __init__(self, body, status=200, headers=None):
        self.body = body
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        if isinstance(self.body, str):
            raise ValueError("not JSON")
        return self.body


class FakePost:
    """Returns the given replies in order and remembers each request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, **request):
        self.calls.append(request)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, Response) else Response(item)


def two_pages():
    return FakePost(reply([{"number": 1}], 2, cursor="next"), reply([{"number": 2}], 2))


def run(out, post, sleeps=None, **options):
    options = {"token": "TOKEN-MARKER", "clock": lambda: NOW, **options}
    sleep = (sleeps if sleeps is not None else []).append
    return github.fetch("owner/name", "2026-05-01", "2026-05-31", out, post=post, sleep=sleep, **options)


def saved(out):
    return sorted(path.name for path in out.iterdir())


def test_gh_01_two_pages_are_saved_and_the_cursor_is_passed(tmp_path):
    post = two_pages()
    assert run(tmp_path, post) == 2
    assert saved(tmp_path) == [
        "owner__name_2026-05-01_2026-05-31_p01.json",
        "owner__name_2026-05-01_2026-05-31_p02.json",
    ]
    assert [call["json"]["variables"]["after"] for call in post.calls] == [None, "next"]
    expected = "repo:owner/name is:pr is:merged linked:issue merged:2026-05-01..2026-05-31"
    assert post.calls[0]["json"]["variables"]["q"] == expected
    assert post.calls[0]["headers"] == {"Authorization": "Bearer TOKEN-MARKER"}
    assert "issueCount" in post.calls[0]["json"]["query"]


def test_gh_02_errors_in_a_200_reply_are_a_failure(tmp_path):
    post = FakePost({"errors": [{"message": "Field does not exist"}]})
    with pytest.raises(github.GitHubError, match="Field does not exist"):
        run(tmp_path, post)
    assert saved(tmp_path) == []


def test_gh_03_a_rejected_token_stops_without_printing_it(tmp_path):
    post = FakePost(Response({"message": "Bad credentials TOKEN-MARKER"}, status=401))
    with pytest.raises(github.GitHubError) as caught:
        run(tmp_path, post)
    assert "401" in str(caught.value)
    assert "TOKEN-MARKER" not in str(caught.value)
    assert len(post.calls) == 1


def test_a_connection_error_never_shows_the_token(tmp_path):
    error = requests.ConnectionError("failed with Bearer TOKEN-MARKER")
    lines: list[str] = []
    with pytest.raises(github.GitHubError) as caught:
        run(tmp_path, FakePost(*[error] * github.ATTEMPTS), report=lines.append)
    assert "TOKEN-MARKER" not in str(caught.value) + "".join(lines)


@pytest.mark.parametrize(
    "limited, wait",
    [
        (Response({"message": "slow down"}, status=429, headers={"retry-after": "7"}), 7),
        (Response({"message": "secondary rate limit"}, status=403), 60),
        (
            Response(
                {"errors": [{"type": "RATE_LIMITED", "message": "limit"}]},
                headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW.timestamp()) + 30)},
            ),
            31,
        ),
    ],
)
def test_gh_04_a_rate_limit_waits_and_retries(tmp_path, limited, wait):
    sleeps: list[float] = []
    assert run(tmp_path, FakePost(limited, reply([{"number": 1}])), sleeps) == 1
    assert sleeps == [wait]


def test_a_forbidden_reply_that_is_not_a_limit_stops(tmp_path):
    post = FakePost(Response({"message": "Resource not accessible"}, status=403))
    with pytest.raises(github.GitHubError, match="403"):
        run(tmp_path, post)
    assert len(post.calls) == 1


def test_a_server_error_is_retried(tmp_path):
    sleeps: list[float] = []
    post = FakePost(Response("<html>", status=502), reply([{"number": 1}]))
    assert run(tmp_path, post, sleeps) == 1
    assert sleeps == [1]


def test_gh_05_a_rerun_downloads_nothing(tmp_path):
    run(tmp_path, two_pages())
    post = FakePost()
    assert run(tmp_path, post, token=None) == 2
    assert post.calls == []


def test_gh_06_a_run_that_stops_halfway_continues(tmp_path):
    first = FakePost(reply([{"number": 1}], 2, cursor="next"), Response({"message": "no"}, status=404))
    with pytest.raises(github.GitHubError):
        run(tmp_path, first)
    second = FakePost(reply([{"number": 2}], 2))
    assert run(tmp_path, second) == 2
    assert [call["json"]["variables"]["after"] for call in second.calls] == ["next"]


def test_gh_07_an_empty_result_is_fine(tmp_path):
    assert run(tmp_path, FakePost(reply())) == 0


@pytest.mark.parametrize("text", ['{"data": {"search": {"nodes": [', "", '{"data": null}'])
def test_gh_08_a_half_written_page_is_fetched_again(tmp_path, text):
    path = tmp_path / "owner__name_2026-05-01_2026-05-31_p01.json"
    path.write_text(text, encoding="utf-8")
    post = FakePost(reply([{"number": 1}]))
    assert run(tmp_path, post) == 1
    assert len(post.calls) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["data"]["search"]["nodes"] == [{"number": 1}]
    assert saved(tmp_path) == [path.name]


@pytest.mark.parametrize(
    "repo",
    ["../name", "owner/..", "owner/.", "owner name/x", "owner/a b", "-o/name", "owner", "a/b/c", "a\\b/c"],
)
def test_gh_09_a_strange_repository_name_is_rejected(tmp_path, repo):
    post = FakePost()
    with pytest.raises(github.GitHubError, match="Not a repository name"):
        github.fetch(repo, "2026-05-01", "2026-05-31", tmp_path, token="t", post=post)
    assert post.calls == []


def test_gh_10_over_1000_results_asks_for_a_smaller_range(tmp_path):
    post = FakePost(reply([{"number": 1}], 1089, cursor="next"))
    with pytest.raises(github.GitHubError, match="smaller date range"):
        run(tmp_path, post)
    assert saved(tmp_path) == []


@pytest.mark.parametrize("date_to", ["2026-07-15", "2026-07-16"])
def test_gh_11_a_range_that_has_not_ended_is_refused(tmp_path, date_to):
    post = FakePost()
    with pytest.raises(github.GitHubError, match="has not finished"):
        github.fetch("owner/name", "2026-07-01", date_to, tmp_path, token="t", post=post, clock=lambda: NOW)
    assert post.calls == []
    assert saved(tmp_path) == []


@pytest.mark.parametrize("first, last", [("May", "2026-05-31"), ("2026-06-01", "2026-05-31")])
def test_bad_dates_are_refused(tmp_path, first, last):
    with pytest.raises(github.GitHubError):
        github.fetch("owner/name", first, last, tmp_path, token="t", post=FakePost(), clock=lambda: NOW)


def test_clone_keeps_the_history_and_runs_once(tiny_repo, tmp_path):
    target = github.clone("owner/name", tmp_path / "repos", url=str(tiny_repo.path))
    assert target.name == "owner__name"
    assert (target / "src" / "added_later.py").is_file()
    assert github.clone("owner/name", tmp_path / "repos", url="does-not-exist") == target


def test_clone_rejects_an_incomplete_folder(tmp_path):
    (tmp_path / "owner__name").mkdir()
    with pytest.raises(github.GitHubError, match="not a complete clone"):
        github.clone("owner/name", tmp_path)


def test_fetch_command_without_a_token_says_how_to_set_one(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    code = cli.main(["fetch", "--repo", "owner/name", "--from", "2026-05-01", "--to", "2026-05-31"])
    assert code == 1
    assert "GITHUB_TOKEN" in capsys.readouterr().err


@pytest.mark.parametrize("body", [{"message": "Bad credentials TOKEN-MARKER"}, {"data": None}, {}])
def test_a_reply_without_data_is_a_failure(tmp_path, body):
    with pytest.raises(github.GitHubError, match="no data") as caught:
        run(tmp_path, FakePost(body))
    assert "TOKEN-MARKER" not in str(caught.value)
    assert saved(tmp_path) == []
