import os
import socket
import subprocess
from types import SimpleNamespace

import config
import pytest

SETTINGS = (
    "GITHUB_TOKEN",
    "GROQ_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "LLM_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "LLM_TOOL_MODE",
    "LLM_TOKENS_PER_MINUTE",
    "LLM_TOKENS_PER_DAY",
    "LLM_REQUESTS_PER_DAY",
    "LLM_PRICE_INPUT_PER_MTOK",
    "LLM_PRICE_OUTPUT_PER_MTOK",
)


@pytest.fixture(autouse=True)
def isolated(request, monkeypatch, tmp_path):
    """No real settings and no network, except in tests marked live."""
    if request.node.get_closest_marker("live"):
        return
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FIXCOMPASS_ENV_FILE", str(tmp_path / "test.env"))

    def refuse(*args, **kwargs):
        raise RuntimeError("network is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(autouse=True)
def fresh_config(isolated, monkeypatch, tmp_path):
    """Work in a temporary folder, and put the environment back after each test."""
    monkeypatch.chdir(tmp_path)
    before = dict(os.environ)
    config.load.cache_clear()
    yield
    config.load.cache_clear()
    os.environ.clear()
    os.environ.update(before)


def git(repo, *args):
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.stdout.strip()


@pytest.fixture
def tiny_repo(tmp_path):
    """Two commits: the code before a fix, then the fix."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    for key, value in (
        ("user.name", "Test"),
        ("user.email", "test@example.com"),
        ("core.autocrlf", "false"),
        ("commit.gpgsign", "false"),
    ):
        git(repo, "config", key, value)
    (repo / "src" / "store.py").write_text("def save_history():\n    pass\n", encoding="utf-8")
    (repo / "src" / "view.py").write_text("def show_chat():\n    pass\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "before the fix")
    old = git(repo, "rev-parse", "HEAD")
    (repo / "src" / "store.py").write_text("SECRET_FIX_MARKER = True\n", encoding="utf-8")
    (repo / "src" / "added_later.py").write_text("SECRET_FIX_MARKER = True\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "SECRET_FIX_MARKER the fix")
    return SimpleNamespace(path=repo, old=old, new=git(repo, "rev-parse", "HEAD"))


@pytest.fixture
def make_pr():
    """A pull request node that passes every filter. Override parts in a test."""

    def build(**changes):
        pr = {
            "number": 15,
            "createdAt": "2026-07-02T00:00:00Z",
            "mergedAt": "2026-07-03T00:00:00Z",
            "title": "Fix history",
            "repository": {"nameWithOwner": "owner/name"},
            "mergeCommit": {
                "oid": "b" * 40,
                "parents": {"nodes": [{"oid": "a" * 40, "associatedPullRequests": {"nodes": []}}]},
            },
            "files": {
                "pageInfo": {"hasNextPage": False},
                "nodes": [{"path": "src/store.py", "changeType": "MODIFIED"}],
            },
            "closingIssuesReferences": {
                "nodes": [
                    {
                        "number": 12,
                        "title": "History lost",
                        "body": "It disappears after refresh",
                        "createdAt": "2026-07-01T00:00:00Z",
                        "lastEditedAt": None,
                        "repository": {"nameWithOwner": "owner/name"},
                    }
                ]
            },
        }
        pr.update(changes)
        return pr

    return build
