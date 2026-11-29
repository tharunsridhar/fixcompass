import socket
import subprocess

import pytest


def test_network_is_blocked():
    with pytest.raises(RuntimeError):
        socket.create_connection(("example.com", 443), timeout=1)


def test_old_commit_has_no_fix(tiny_repo):
    shown = subprocess.run(
        ["git", "-C", str(tiny_repo.path), "show", f"{tiny_repo.old}:src/store.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "SECRET_FIX_MARKER" not in shown


def test_sample_pull_request_is_complete(make_pr):
    assert len(make_pr()["closingIssuesReferences"]["nodes"]) == 1
