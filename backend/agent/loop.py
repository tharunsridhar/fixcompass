"""The agent: ask the model, run the tools it calls, stop when it submits files."""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from schema import Rule

from agent import prompts, tools
from agent.llm import LLM, BadToolCall, CallFailed, RequestTooLarge, estimate_tokens
from agent.providers.base import REFUSED, Reply, Tool, ToolCall, ToolResult

MAX_STEPS = 12
TRIM_TOKENS = 6_000  # starting value
NOTE_CHARS = 160  # starting value: what is remembered of a removed result
SEEN_FILES = 60  # starting value: most paths listed for the last steps
FOUND_PATH = re.compile(r"^(?:likely file: (.+)|([^\n:\[]+):\d+:.*)$", re.MULTILINE)
SUBMIT_ONLY = tuple(tool for tool in tools.TOOLS if tool.name == "submit")
REMOVED = "[removed to save tokens]"
SHORTENED = "\n[cut to save tokens]"
SHORTEST_RESULT = 400  # characters kept of a new result that has to be shortened
SHRINK_TRIES = 2
SHRINK_STEP = 1.3
JSON_RESULT_STARTS = ("Result of the tool call:", "Error of the tool call:")


@dataclass
class Outcome:
    status: str = "step_limit"
    files: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(
        default_factory=lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cached_replies": 0}
    )
    answered_by: list[str] = field(default_factory=list)
    error: str | None = None

    def count(self, reply: Reply) -> None:
        # A cached reply costs nothing, but its tokens are still what the case needed.
        self.usage["cached_replies" if reply.cached else "requests"] += 1
        self.usage["input_tokens"] += reply.input_tokens
        self.usage["output_tokens"] += reply.output_tokens
        if reply.model and reply.model not in self.answered_by:
            self.answered_by.append(reply.model)


def check_files(repo: str, sha: str, files: Any) -> list[dict[str, Any]]:
    """The submitted files, ranked. Raises ToolError with what is wrong."""
    if not isinstance(files, list) or not 1 <= len(files) <= 5:
        raise tools.ToolError("submit needs a list of 1 to 5 files.")
    ranked: list[dict[str, Any]] = []
    missing: list[str] = []
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise tools.ToolError("Each file needs a path and a reason.")
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise tools.ToolError(f"Give a reason for {item['path']!r}.")
        path = tools.check_path(item["path"])
        if not path or tools.object_kind(repo, sha, path) != "blob":
            missing.append(item["path"])
            continue
        if any(entry["path"] == path for entry in ranked):
            raise tools.ToolError(f"{path!r} is listed twice.")
        ranked.append({"rank": len(ranked) + 1, "path": path, "reason": reason.strip()})
    if missing:
        raise tools.ToolError(f"There is no file {', '.join(map(repr, missing))} in the repository.")
    return ranked


def _is_tool_result(message: dict[str, Any]) -> bool:
    if message.get("role") == "tool":
        return True
    content = message.get("content")
    return (
        message.get("role") == "user" and isinstance(content, str) and content.startswith(JSON_RESULT_STARTS)
    )


def request_estimate(system: str, history: list[dict[str, Any]]) -> int:
    return estimate_tokens(system, history, [tool.parameters for tool in tools.TOOLS])


def note_for(name: str, result: str, ok: bool) -> str:
    """One short line saying what a result showed, kept after the result itself is removed."""
    if not ok:
        text = f"{name} failed: {result}"
    elif name == "search_code":
        text = f"search found: {', '.join(found_paths(result)) or 'nothing'}"
    elif name == "read_file":
        header = result.split("\n", 1)[0]
        defined = re.findall(
            r"^\d+:\s*(?:export\s+)?(?:async\s+)?(?:def|class|function)\s+(\w+)", result, re.MULTILINE
        )
        text = f"read {header}" + (f"; defines {', '.join(defined)}" if defined else "")
    else:
        text = f"{name} showed: {result}"
    return " ".join(text.split())[:NOTE_CHARS]


def found_paths(result: str) -> list[str]:
    """The files a search result names, once each, in order."""
    return list(dict.fromkeys(ranked or matched for ranked, matched in FOUND_PATH.findall(result)))


def files_in(name: str, arguments: dict[str, Any], result: str) -> list[str]:
    """The files one successful tool result showed to the model."""
    path = str(arguments.get("path") or "")
    if name == "search_code":
        return found_paths(result)
    if name in ("read_file", "file_history"):
        return [tools.check_path(path)]
    if name == "list_dir":  # entries are full paths; folders end in "/", notes in "]"
        return [line for line in result.split("\n") if line and not line.endswith(("/", "]"))]
    return []


def seen_files(seen: Mapping[str, int]) -> list[str]:
    """Files that were read come first, then searched, then only listed."""
    return sorted(seen, key=lambda path: seen[path])[:SEEN_FILES]


def trim(
    system: str,
    history: list[dict[str, Any]],
    keep_from: int,
    scale: float = 1.0,
    notes: Mapping[int, str] | None = None,
) -> None:
    """Make the request fit. Every message and id stays.

    The oldest tool results are replaced by their notes first. If the newest ones are still too
    much, they are shortened. `scale` is how many real tokens the provider counted for each
    estimated one.
    """

    def over() -> int:
        return int(request_estimate(system, history) * scale) - TRIM_TOKENS

    def replace(position: int, content: str) -> None:
        message = history[position]
        if message["role"] == "user":  # JSON mode: keep the start that marks a tool result
            content = f"{JSON_RESULT_STARTS[0]}\n{content}"
        history[position] = {**message, "content": content}

    for position, message in enumerate(history[:keep_from]):
        if over() <= 0:
            return
        if _is_tool_result(message):
            note = (notes or {}).get(position)
            replace(position, f"{REMOVED} {note}" if note else REMOVED)
    newest = [i for i in range(keep_from, len(history)) if _is_tool_result(history[i])]
    # The longest result is halved each time, until the request fits or nothing gets shorter.
    while newest and over() > 0:
        position = max(newest, key=lambda i: len(history[i]["content"]))
        content = history[position]["content"]
        if history[position]["role"] == "user":
            content = content.split("\n", 1)[1]
        tail = content.rsplit("\n", 1)[-1]
        steps = f"\n{tail}" if tail.startswith("[") and "step" in tail else ""
        shorter = content[: max(len(content) // 2, SHORTEST_RESULT)] + SHORTENED + steps
        if len(shorter) >= len(content):
            return
        replace(position, shorter)


def run(
    llm: LLM,
    repo: str,
    sha: str,
    issue: str,
    *,
    rules: Sequence[Rule] = (),
    candidates: Sequence[str] = (),
    max_steps: int = MAX_STEPS,
    on_step: Callable[[int, str, Outcome], None] = lambda number, tool, outcome: None,
) -> Outcome:
    """Find the files for one issue. Limits and fatal model errors are raised to the caller.

    candidates are files to start from, listed after the issue.
    """
    tools.check_sha(sha)
    system = prompts.system_prompt(max_steps, rules)
    issue = prompts.with_candidates(issue, candidates)
    history: list[dict[str, Any]] = [{"role": "user", "content": issue}]
    outcome = Outcome()
    newest = len(history)  # the results from here on are never trimmed
    refused_submit = False
    scale = 1.0  # real tokens for each estimated token, learned from the replies
    notes: dict[int, str] = {}  # position in the history -> what that result showed
    # file -> 0 if read, 1 if found by a search or given at the start, 2 if only listed
    seen: dict[str, int] = dict.fromkeys(candidates, 1)

    for number in range(1, max_steps + 1):
        # On the last two steps only submit is offered, so one refused reply still leaves a try.
        # A provider whose history cannot be edited keeps the same tools throughout.
        last = number >= max_steps - 1 and llm.provider.can_trim_history
        if last and number == max_steps - 1:
            # Some models go on calling the tools they used before. Starting again with a summary
            # leaves them nothing to copy.
            system = prompts.final_system(rules)
            request = prompts.final_request(issue, list(notes.values()), seen_files(seen))
            history = [{"role": "user", "content": request}]
            newest, notes = len(history), {}
        offered = SUBMIT_ONLY if last else tools.TOOLS
        left = prompts.steps_left(max_steps - number)
        try:
            reply, scale = _ask(llm, system, history, newest, scale, notes, offered)
        except CallFailed as error:
            outcome.status, outcome.error = "provider_error", str(error)
            return outcome
        except BadToolCall as error:
            outcome.error = str(error)
            history.append({"role": "user", "content": f"{_reminder(number, max_steps)} {left}"})
            on_step(number, "bad tool call", outcome)
            continue
        outcome.error = None
        outcome.count(reply)
        if reply.stop == REFUSED:
            outcome.status = "refused"
            return outcome
        if reply.assistant_message.get("content") != []:
            history.append(reply.assistant_message)
        newest = len(history)
        if not reply.tool_calls:
            history.append({"role": "user", "content": f"{_reminder(number, max_steps)} {left}"})
            on_step(number, "no tool call", outcome)
            continue

        results: list[ToolResult] = []
        remembered: list[str] = []
        for call in reply.tool_calls:
            result, ok = _use_tool(repo, sha, call, outcome)
            outcome.steps.append(
                {
                    "n": number,
                    "tool": call.name,
                    "arguments": _short(call.arguments),
                    "result_chars": len(result),
                    "ok": ok,
                }
            )
            on_step(number, call.name, outcome)
            if call.name == "submit" and not call.error:
                if ok:
                    outcome.status = "submitted"
                    return outcome
                if refused_submit:
                    outcome.status, outcome.error = "invalid_submit", result
                    return outcome
                refused_submit = True
                result += " Correct it and submit once more."
            results.append(ToolResult(call.id, result, is_error=not ok))
            remembered.append(note_for(call.name, result, ok))
            if ok and call.name != "submit":
                rank = {"read_file": 0, "file_history": 0, "search_code": 1}.get(call.name, 2)
                for found in files_in(call.name, call.arguments, result):
                    seen[found] = min(rank, seen.get(found, rank))
        results[-1].content += f"\n{left}"
        messages = llm.provider.tool_result_messages(results)
        if len(messages) == len(results):
            notes.update(enumerate(remembered, start=len(history)))
        else:  # several results travel in one message
            notes[len(history)] = "; ".join(remembered)
        history.extend(messages)
    return outcome


def _reminder(number: int, max_steps: int) -> str:
    """What to say after a reply that did nothing, depending on how close the end is."""
    return prompts.LAST_REMINDER if max_steps - number <= 2 else prompts.REMINDER


def _ask(
    llm: LLM,
    system: str,
    history: list[dict[str, Any]],
    newest: int,
    scale: float,
    notes: Mapping[int, str],
    offered: Sequence[Tool],
) -> tuple[Reply, float]:
    """One model reply, making the request smaller if the provider says it is too large."""
    can_trim = llm.provider.can_trim_history
    tries = 0
    while True:
        if can_trim:
            trim(system, history, newest, scale, notes)
        estimate = request_estimate(system, history)
        try:
            reply = llm.complete(system, history, offered)
        except RequestTooLarge:
            if not can_trim or tries >= SHRINK_TRIES:
                raise
            tries += 1
            # Aim below this request's size, even if the estimate said it already fitted.
            scale = max(scale, TRIM_TOKENS / max(estimate, 1)) * SHRINK_STEP
            continue
        if reply.input_tokens:
            scale = max(reply.input_tokens / max(estimate, 1), 1.0)
        return reply, scale


def _use_tool(repo: str, sha: str, call: ToolCall, outcome: Outcome) -> tuple[str, bool]:
    if call.error:
        return call.error, False
    try:
        if call.name == "submit":
            outcome.files = check_files(repo, sha, call.arguments.get("files"))
            return "Accepted.", True
        return tools.run_tool(repo, sha, call.name, call.arguments), True
    except tools.ToolError as error:
        return str(error), False


def _short(arguments: dict[str, Any]) -> dict[str, Any]:
    """Arguments for the saved run, without letting one huge value fill the file."""
    text = json.dumps(arguments, ensure_ascii=False)
    return arguments if len(text) <= 1_000 else {"cut": text[:1_000]}
