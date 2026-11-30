import pytest
from agent import tools
from conftest import git


def test_search_never_sees_the_fix(tiny_repo):
    repo = str(tiny_repo.path)
    normal = tools.search_code(repo, tiny_repo.old, "save_history")
    assert isinstance(normal, list)
    assert any("store.py" in line for line in normal)
    found = tools.search_code(repo, tiny_repo.old, "SECRET_FIX_MARKER")
    assert isinstance(found, list)
    assert not any("SECRET_FIX_MARKER = True" in line for line in found)


def test_listing_hides_files_added_later(tiny_repo):
    listed = tools.list_dir(str(tiny_repo.path), tiny_repo.old, "src")
    assert isinstance(listed, list)
    assert any("store.py" in entry for entry in listed)
    assert not any("added_later" in entry for entry in listed)


def test_history_stops_at_the_base_commit(tiny_repo):
    history = tools.file_history(str(tiny_repo.path), tiny_repo.old, "src/store.py")
    assert isinstance(history, list)
    assert any("before the fix" in line for line in history)
    assert not any("SECRET_FIX_MARKER" in line for line in history)


def test_read_file_shows_the_old_text(tiny_repo):
    text = tools.read_file(str(tiny_repo.path), tiny_repo.old, "src/store.py", 1, 10)
    assert "save_history" in text
    assert "SECRET_FIX_MARKER" not in text


def test_missing_file_is_not_reported_as_unsafe(tiny_repo):
    with pytest.raises(tools.ToolError) as caught:
        tools.read_file(str(tiny_repo.path), tiny_repo.old, "src/nothing.py", 1, 10)
    assert not isinstance(caught.value, tools.UnsafeInput)


@pytest.mark.parametrize(
    "path",
    [
        "../secret",
        "..\\secret",
        "/etc/passwd",
        "\\Windows\\win.ini",
        "C:\\Windows\\win.ini",
        "C:secret",
        "--output=x",
    ],
)
def test_unsafe_paths_are_rejected(tiny_repo, path):
    with pytest.raises(tools.UnsafeInput):
        tools.read_file(str(tiny_repo.path), tiny_repo.old, path, 1, 10)


@pytest.mark.parametrize("sha", ["HEAD", "main", "--all", "a" * 39])
def test_only_full_commit_ids_are_accepted(tiny_repo, sha):
    with pytest.raises(tools.UnsafeInput):
        tools.read_file(str(tiny_repo.path), sha, "src/store.py", 1, 10)


def repo_with(tiny_repo, name, content):
    """Add one file in a new commit and return that commit."""
    path = tiny_repo.path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    git(tiny_repo.path, "add", "-A")
    git(tiny_repo.path, "commit", "-q", "-m", "add a file")
    return git(tiny_repo.path, "rev-parse", "HEAD")


def run(tiny_repo, name, sha=None, **arguments):
    return tools.run_tool(str(tiny_repo.path), sha or tiny_repo.old, name, arguments)


def test_tl_02_no_matches_is_not_an_error(tiny_repo):
    found = tools.search_code(str(tiny_repo.path), tiny_repo.old, "zebra")
    assert all(line.startswith("likely file: ") for line in found)


def test_search_shows_the_line(tiny_repo):
    found = tools.search_code(str(tiny_repo.path), tiny_repo.old, "SAVE_HISTORY")
    assert found[0] == "src/store.py:1:def save_history():"


@pytest.mark.parametrize("query", ['"', "'", ";", "& echo x", "$(whoami)", "-n", "--all", "a|b", "*.py"])
def test_tl_03_a_query_is_only_text(tiny_repo, query):
    assert isinstance(tools.search_code(str(tiny_repo.path), tiny_repo.old, query), list)


@pytest.mark.parametrize("query", ["", "   ", None, "a\0b"])
def test_an_empty_query_is_refused(tiny_repo, query):
    with pytest.raises(tools.ToolError):
        tools.search_code(str(tiny_repo.path), tiny_repo.old, query)


def test_tl_04_a_long_result_is_cut_and_says_so(tiny_repo):
    sha = repo_with(tiny_repo, "long.txt", b"".join(b"x" * 300 + b"\n" for _ in range(100)))
    text = run(tiny_repo, "read_file", sha, path="long.txt")
    assert len(text) == tools.RESULT_CHARS and text.endswith(tools.CUT_NOTE)


def test_read_file_gives_at_most_80_lines(tiny_repo):
    sha = repo_with(tiny_repo, "many.txt", b"".join(b"%d\n" % number for number in range(1, 201)))
    text = tools.read_file(str(tiny_repo.path), sha, "many.txt", 50, 200)
    assert text.startswith("many.txt, lines 50 to 129 of 200") and text.endswith("129: 129")
    assert run(tiny_repo, "read_file", sha, path="many.txt", start="190").endswith("200: 200")


def test_long_lists_are_cut(tiny_repo):
    for number in range(120):
        (tiny_repo.path / f"f{number:03}.txt").write_text("history\n" * 1, encoding="utf-8")
    sha = repo_with(tiny_repo, "last.txt", b"history\n")
    listed = tools.list_dir(str(tiny_repo.path), sha, "")
    assert len(listed) == tools.LIST_ENTRIES + 1 and "more entries" in listed[-1]
    found = tools.search_code(str(tiny_repo.path), sha, "history")
    assert "more matching lines" in found[tools.SEARCH_LINES]


def test_the_top_folder_shows_folders(tiny_repo):
    for path in ("", ".", "./"):
        assert tools.list_dir(str(tiny_repo.path), tiny_repo.old, path) == ["src/"]


@pytest.mark.parametrize("start, end", [(5, 9), (9, 5), (0, 0), ("a", 2)])
def test_tl_05_a_bad_line_range(tiny_repo, start, end):
    with pytest.raises(tools.ToolError):
        tools.read_file(str(tiny_repo.path), tiny_repo.old, "src/store.py", start, end)


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("read_file", {"path": "src"}),
        ("read_file", {"path": "nope.py"}),
        ("list_dir", {"path": "nope"}),
        ("list_dir", {"path": "src/store.py"}),
        ("file_history", {"path": "nope.py"}),
        ("file_history", {"path": ""}),
        ("read_file", {}),
        ("delete_file", {"path": "src"}),
        ("read_file", {"path": 7}),
    ],
)
def test_tl_06_other_bad_requests(tiny_repo, name, arguments):
    with pytest.raises(tools.ToolError) as caught:
        run(tiny_repo, name, **arguments)
    assert not isinstance(caught.value, tools.UnsafeInput)


def test_tl_07_invalid_utf8(tiny_repo):
    sha = repo_with(tiny_repo, "latin.txt", b"caf\xe9 history\n")
    assert "caf" in tools.read_file(str(tiny_repo.path), sha, "latin.txt")
    assert tools.search_code(str(tiny_repo.path), sha, "history")


def test_a_binary_file_is_not_read(tiny_repo):
    sha = repo_with(tiny_repo, "image.bin", b"\0\1\2")
    with pytest.raises(tools.ToolError, match="not a text file"):
        tools.read_file(str(tiny_repo.path), sha, "image.bin")


@pytest.mark.parametrize("name", ["list_dir", "read_file", "file_history"])
def test_tl_08_unsafe_input_is_refused_before_git_runs(tiny_repo, monkeypatch, name):
    def fail(*args, **kwargs):
        raise AssertionError("git ran")

    monkeypatch.setattr(tools.subprocess, "run", fail)
    for path, sha in (("../x", tiny_repo.old), ("src/store.py", "HEAD")):
        with pytest.raises(tools.UnsafeInput):
            run(tiny_repo, name, sha, path=path)


def test_pathspec_magic_is_plain_text(tiny_repo):
    with pytest.raises(tools.ToolError):
        tools.file_history(str(tiny_repo.path), tiny_repo.old, ":(glob)**")


def test_a_backslash_path_is_found(tiny_repo):
    assert "save_history" in tools.read_file(str(tiny_repo.path), tiny_repo.old, "src\\store.py")


def test_tl_09_run_tool_returns_text(tiny_repo):
    for name, arguments in (
        ("search_code", {"query": "history"}),
        ("list_dir", {}),
        ("file_history", {"path": "src/store.py"}),
    ):
        assert isinstance(run(tiny_repo, name, **arguments), str)


@pytest.mark.parametrize("names", [("start", "end"), ("line_start", "line_end"), ("start_line", "end_line")])
def test_other_names_for_line_numbers_are_understood(tiny_repo, names):
    sha = repo_with(tiny_repo, "many.txt", b"".join(b"%d\n" % number for number in range(1, 201)))
    arguments = {"path": "many.txt", names[0]: 120, names[1]: 122}
    assert run(tiny_repo, "read_file", sha, **arguments).startswith("many.txt, lines 120 to 122 of 200")


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("search_code", {"query": "history", "path": "src/store.py"}),
        ("read_file", {"path": "src/store.py", "offset": 3}),
        ("list_dir", {"path": "src", "depth": 2}),
    ],
)
def test_an_unknown_argument_is_reported_not_ignored(tiny_repo, name, arguments):
    with pytest.raises(tools.ToolError, match="does not take"):
        run(tiny_repo, name, **arguments)


@pytest.mark.parametrize("path", [" src/store.py", "src/store.py ", "	src/store.py"])
def test_spaces_around_a_path_are_ignored(tiny_repo, path):
    assert "save_history" in tools.read_file(str(tiny_repo.path), tiny_repo.old, path)


@pytest.mark.parametrize("path", [" /etc/passwd", " ../secret", " --output=x", " C:secret "])
def test_spaces_do_not_hide_an_unsafe_path(tiny_repo, path):
    with pytest.raises(tools.UnsafeInput):
        tools.read_file(str(tiny_repo.path), tiny_repo.old, path)
