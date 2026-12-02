import pytest
from conftest import git
from eval import bm25, keyword
from schema import Case


def commit(repo, files):
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init", "-q", "-b", "main")
        for key, value in (
            ("user.name", "Test"),
            ("user.email", "test@example.com"),
            ("core.autocrlf", "false"),
            ("commit.gpgsign", "false"),
        ):
            git(repo, "config", key, value)
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    return git(repo, "rev-parse", "HEAD")


def rank(repo, sha, query, tmp_path, **options):
    return bm25.rank_files(repo, sha, query, cache_dir=tmp_path / "cache", **options)


def test_bm_01_the_matching_file_is_first(tmp_path):
    sha = commit(
        tmp_path / "r",
        {
            "a.py": "def draw_window(): pass",
            "b.py": "def save_history(): pass",
            "c.py": "def open_socket(): pass",
        },
    )
    assert rank(tmp_path / "r", sha, "history is lost after saving", tmp_path)[0] == "b.py"


def test_a_match_wins_even_with_only_two_files(tmp_path):
    sha = commit(tmp_path / "r", {"a.py": "window", "b.py": "history"})
    assert rank(tmp_path / "r", sha, "history", tmp_path)[0] == "b.py"


def test_bm_02_camel_and_snake_case_give_the_same_words():
    assert bm25.tokenize("saveHistory") == bm25.tokenize("save_history") == ["save", "history"]
    assert bm25.tokenize("HTTPServer v2, 404!") == ["http", "server", "v2", "404"]


def test_bm_03_binary_and_large_files_are_skipped(tmp_path):
    sha = commit(
        tmp_path / "r",
        {
            "binary.dat": b"history\0history",
            "large.txt": "history " * (bm25.MAX_FILE_BYTES // 8 + 10),
            "small.py": "history",
            "other.py": "window",
        },
    )
    assert rank(tmp_path / "r", sha, "history", tmp_path) == ["small.py", "other.py"]


def test_bm_04_a_second_run_reads_the_cache(tmp_path, monkeypatch):
    sha = commit(tmp_path / "r", {"a.py": "window", "b.py": "history"})
    first = rank(tmp_path / "r", sha, "history", tmp_path)
    bm25.build_index.cache_clear()

    def fail(*args):
        raise AssertionError("the files were read again")

    monkeypatch.setattr(bm25, "read_blobs", fail)
    assert rank(tmp_path / "r", sha, "history", tmp_path) == first


def test_only_kept_files_are_named(tmp_path):
    sha = commit(tmp_path / "r", {"a.py": "window", "b.py": "history", "c.py": "history history"})
    kept = rank(tmp_path / "r", sha, "history", tmp_path, k=2, keep=lambda path: path != "c.py")
    assert kept == ["b.py", "a.py"]


def test_the_baseline_leaves_out_files_that_never_count(tmp_path):
    words = "history is lost after refresh"
    sha = commit(
        tmp_path / "r",
        {
            "tests/test_store.py": words,
            "docs/history.rst": words,
            "README.md": words,
            "src/store.py": "history",
        },
    )
    case = Case("owner/name", 1, 1, "History lost", "after refresh", sha, ["src/store.py"], "")
    result = keyword.predict(case, tmp_path / "r", "run")
    assert [item["path"] for item in result["files"]] == ["src/store.py"]


def test_bm_05_files_added_later_are_absent(tiny_repo, tmp_path):
    found = rank(tiny_repo.path, tiny_repo.old, "SECRET_FIX_MARKER save history", tmp_path)
    assert "src/added_later.py" not in found
    assert found[0] == "src/store.py"


def test_bm_06_empty_query_and_empty_repository(tiny_repo, tmp_path):
    assert rank(tiny_repo.path, tiny_repo.old, "  ...  ", tmp_path) == []
    sha = commit(tmp_path / "empty", {})
    assert rank(tmp_path / "empty", sha, "history", tmp_path) == []


def test_bm_07_fewer_files_than_k(tiny_repo, tmp_path):
    assert len(rank(tiny_repo.path, tiny_repo.old, "history", tmp_path, k=50)) == 2


def test_paths_with_spaces_and_other_letters(tmp_path):
    sha = commit(tmp_path / "r", {"my folder/na\u00efve file.py": "history", "b.py": "window"})
    assert rank(tmp_path / "r", sha, "history", tmp_path)[0] == "my folder/na\u00efve file.py"


@pytest.mark.parametrize("sha", ["HEAD", "--all", "a" * 39])
def test_only_full_commit_ids(tiny_repo, tmp_path, sha):
    with pytest.raises(ValueError, match="40 hexadecimal"):
        rank(tiny_repo.path, sha, "history", tmp_path)
