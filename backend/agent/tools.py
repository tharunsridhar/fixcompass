"""What the agent can do: look at the code of one old commit, and nothing else.

Every command is a list of arguments, never a shell string. The model supplies words and paths.
The commit comes from the caller.
"""

import re
import subprocess
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from eval import bm25

from agent.providers.base import Tool

SEARCH_LINES = 10
SEARCH_LINE_CHARS = 200
SEARCH_FILES = 5
LIST_ENTRIES = 100
READ_LINES = 80
HISTORY_COMMITS = 5
RESULT_CHARS = 4_000
CUT_NOTE = "\n[cut: the result was longer than 4,000 characters]"
GIT_SECONDS = 120


class ToolError(ValueError):
    """The tool cannot do this. The model gets the message."""


class UnsafeInput(ToolError):
    """The path or commit id is refused before git runs."""


def check_sha(sha: str) -> str:
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        raise UnsafeInput("A commit id must be 40 hexadecimal characters.")
    return sha


def check_path(path: str) -> str:
    """Return the path as git writes it, refusing anything that could leave the repository."""
    if not isinstance(path, str):
        raise ToolError("A path must be text.")
    path = path.strip(" \t\r\n")  # models sometimes add a space, which wasted a step once
    if (
        "\0" in path
        or path.startswith("-")
        or PurePosixPath(path).anchor
        or PureWindowsPath(path).anchor
        or ".." in PureWindowsPath(path).parts
    ):
        raise UnsafeInput(f"Refused path {path!r}. Use a path inside the repository, such as src/app.py.")
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def _git(repo: str, *args: str, ok: tuple[int, ...] = (0,)) -> str:
    command = ["git", "-C", repo, "-c", "core.quotepath=false", "--literal-pathspecs", *args]
    try:
        done = subprocess.run(
            command, capture_output=True, encoding="utf-8", errors="replace", timeout=GIT_SECONDS
        )
    except subprocess.TimeoutExpired:
        raise ToolError("The search took too long.") from None
    if done.returncode not in ok:
        raise ToolError(f"git {args[0]} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def cut(text: str) -> str:
    if len(text) <= RESULT_CHARS:
        return text
    return text[: RESULT_CHARS - len(CUT_NOTE)] + CUT_NOTE


def object_kind(repo: str, sha: str, path: str) -> str | None:
    """'blob' for a file, 'tree' for a folder, or None if the commit has no such path."""
    check_sha(sha)
    path = check_path(path)
    try:
        return _git(repo, "cat-file", "-t", f"{sha}:{path}").strip()
    except ToolError:
        return None


def search_code(repo: str, sha: str, query: str) -> list[str]:
    """Lines holding the words as written, then the files that match them best by keywords."""
    check_sha(sha)
    if not isinstance(query, str) or not query.strip() or "\0" in query:
        raise ToolError("Give some text to search for.")
    # Exit code 1 only means that nothing matched.
    output = _git(repo, "grep", "-n", "-I", "-i", "-F", "-e", query, sha, "--", ok=(0, 1))
    lines = [line.removeprefix(f"{sha}:")[:SEARCH_LINE_CHARS] for line in output.split("\n") if line]
    found = lines[:SEARCH_LINES]
    if len(lines) > SEARCH_LINES:
        found.append(f"[{len(lines) - SEARCH_LINES} more matching lines not shown]")
    try:
        ranked = bm25.rank_files(repo, sha, query, k=SEARCH_FILES)
    except ValueError as error:
        raise ToolError(str(error)) from None
    return found + [f"likely file: {path}" for path in ranked]


def list_dir(repo: str, sha: str, path: str = "") -> list[str]:
    check_sha(sha)
    path = check_path(path)
    where = ["--", f"{path}/"] if path else []
    output = _git(repo, "ls-tree", "-z", sha, *where)
    entries = []
    for entry in output.split("\0"):
        if entry:
            details, name = entry.split("\t", 1)
            entries.append(f"{name}/" if details.split()[1] == "tree" else name)
    if path and not entries:
        raise ToolError(f"There is no folder {path!r}.")
    if len(entries) > LIST_ENTRIES:
        hidden = len(entries) - LIST_ENTRIES
        entries = entries[:LIST_ENTRIES] + [f"[{hidden} more entries not shown]"]
    return entries


def read_file(repo: str, sha: str, path: str, start: int = 1, end: int = READ_LINES) -> str:
    """Numbered lines start to end, at most 80 of them. A link is shown as text, never followed."""
    check_sha(sha)
    path = check_path(path)
    if object_kind(repo, sha, path) != "blob":
        raise ToolError(f"There is no file {path!r}.")
    if not isinstance(start, int) or not isinstance(end, int) or start > end or end < 1:
        raise ToolError("start and end must be line numbers, with start not after end.")
    content = _git(repo, "show", f"{sha}:{path}")
    if "\0" in content:
        raise ToolError(f"{path!r} is not a text file.")
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    start = max(start, 1)
    if start > len(lines):
        raise ToolError(f"{path!r} has {len(lines)} lines.")
    end = min(end, len(lines), start + READ_LINES - 1)
    body = "\n".join(f"{number}: {lines[number - 1]}" for number in range(start, end + 1))
    return cut(f"{path}, lines {start} to {end} of {len(lines)}\n{body}")


def file_history(repo: str, sha: str, path: str) -> list[str]:
    check_sha(sha)
    path = check_path(path)
    if not path:
        raise ToolError("Give the path of a file.")
    output = _git(
        repo, "log", "-n", str(HISTORY_COMMITS), "--date=short", "--format=%h %ad %s", sha, "--", path
    )
    lines = [line for line in output.split("\n") if line]
    if not lines:
        raise ToolError(f"There is no history for {path!r}.")
    return lines


def _schema(required: list[str], **properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


_TEXT = {"type": "string"}
_LINE = {"type": "integer"}

TOOLS = (
    Tool(
        "search_code",
        "Find lines containing some text, and the files that best match it.",
        _schema(["query"], query=_TEXT),
    ),
    Tool("list_dir", "List a folder. Use an empty path for the top folder.", _schema(["path"], path=_TEXT)),
    Tool(
        "read_file", "Read up to 80 lines of a file.", _schema(["path"], path=_TEXT, start=_LINE, end=_LINE)
    ),
    Tool("file_history", "The last 5 commits that changed a file.", _schema(["path"], path=_TEXT)),
    Tool(
        "submit",
        "Give your answer: 1 to 5 files that most likely need changes, best first.",
        _schema(
            ["files"],
            files={
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": _schema(["path", "reason"], path=_TEXT, reason=_TEXT),
            },
        ),
    ),
)


def _line_number(value: Any, default: int) -> Any:
    if value is None:
        return default
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return value


# Other names models use for the same arguments.
ALIASES = {"line_start": "start", "start_line": "start", "line_end": "end", "end_line": "end"}


def _arguments(name: str, given: dict[str, Any]) -> dict[str, Any]:
    """The arguments under their proper names. An unknown one is an error, never ignored."""
    schema = next((tool.parameters for tool in TOOLS if tool.name == name), None)
    if schema is None or name == "submit":
        raise ToolError(f"There is no tool called {name!r}.")
    known = schema["properties"]
    named = {key if key in known else ALIASES.get(key, key): value for key, value in given.items()}
    unknown = sorted(set(named) - set(known))
    if unknown:
        raise ToolError(f"{name} does not take {', '.join(unknown)}. It takes: {', '.join(known)}.")
    return named


def run_tool(repo: str, sha: str, name: str, arguments: dict[str, Any]) -> str:
    """Run one of the looking tools and return the text for the model, cut to length."""
    arguments = _arguments(name, arguments)

    def need(key: str) -> Any:
        if key not in arguments:
            raise ToolError(f"{name} needs the argument {key!r}.")
        return arguments[key]

    if name == "search_code":
        lines = search_code(repo, sha, need("query"))
    elif name == "list_dir":
        lines = list_dir(repo, sha, arguments.get("path") or "")
    elif name == "read_file":
        start = _line_number(arguments.get("start"), 1)
        default_end = start + READ_LINES - 1 if isinstance(start, int) else READ_LINES
        return read_file(repo, sha, need("path"), start, _line_number(arguments.get("end"), default_end))
    elif name == "file_history":
        lines = file_history(repo, sha, need("path"))
    else:
        raise ToolError(f"There is no tool called {name!r}.")
    return cut("\n".join(lines) or "Nothing found.")
