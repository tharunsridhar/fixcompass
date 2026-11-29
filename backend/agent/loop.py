"""The agent: ask the model, run the tools it calls, stop when it submits files."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from schema import Rule

from agent import prompts, tools
from agent.llm import LLM, CallFailed, estimate_tokens
from agent.providers.base import REFUSED, Reply, ToolCall, ToolResult

MAX_STEPS = 12
TRIM_TOKENS = 6_000  # starting value
REMOVED = "[removed to save tokens]"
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
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise tools.ToolError("Each file needs a path and a reason.")
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise tools.ToolError(f"Give a reason for {item['path']!r}.")
        path = tools.check_path(item["path"])
        if not path or tools.object_kind(repo, sha, path) != "blob":
            raise tools.ToolError(f"There is no file {item['path']!r} in the repository.")
        if any(entry["path"] == path for entry in ranked):
            raise tools.ToolError(f"{path!r} is listed twice.")
        ranked.append({"rank": len(ranked) + 1, "path": path, "reason": reason.strip()})
    return ranked


def _is_tool_result(message: dict[str, Any]) -> bool:
    if message.get("role") == "tool":
        return True
    content = message.get("content")
    return (
        message.get("role") == "user" and isinstance(content, str) and content.startswith(JSON_RESULT_STARTS)
    )


def trim(system: str, history: list[dict[str, Any]], keep_from: int) -> None:
    """Empty the oldest tool results until the request fits. Every message and id stays."""
    definitions = [tool.parameters for tool in tools.TOOLS]
    for position, message in enumerate(history[:keep_from]):
        if estimate_tokens(system, history, definitions) <= TRIM_TOKENS:
            return
        if _is_tool_result(message):
            if message["role"] == "user":
                history[position] = {**message, "content": f"{JSON_RESULT_STARTS[0]}\n{REMOVED}"}
            else:
                history[position] = {**message, "content": REMOVED}


def run(
    llm: LLM,
    repo: str,
    sha: str,
    issue: str,
    *,
    rules: Sequence[Rule] = (),
    max_steps: int = MAX_STEPS,
    on_step: Callable[[int, str, Outcome], None] = lambda number, tool, outcome: None,
) -> Outcome:
    """Find the files for one issue. Limits and fatal model errors are raised to the caller."""
    tools.check_sha(sha)
    system = prompts.system_prompt(max_steps, rules)
    history: list[dict[str, Any]] = [{"role": "user", "content": issue}]
    outcome = Outcome()
    newest = len(history)  # the results from here on are never trimmed
    refused_submit = False

    for number in range(1, max_steps + 1):
        if llm.provider.can_trim_history:
            trim(system, history, newest)
        try:
            reply = llm.complete(system, history, tools.TOOLS)
        except CallFailed as error:
            outcome.status, outcome.error = "provider_error", str(error)
            return outcome
        outcome.count(reply)
        if reply.stop == REFUSED:
            outcome.status = "refused"
            return outcome
        if reply.assistant_message.get("content") != []:
            history.append(reply.assistant_message)
        left = prompts.steps_left(max_steps - number)
        newest = len(history)
        if not reply.tool_calls:
            history.append({"role": "user", "content": f"{prompts.REMINDER} {left}"})
            on_step(number, "no tool call", outcome)
            continue

        results: list[ToolResult] = []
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
        results[-1].content += f"\n{left}"
        history.extend(llm.provider.tool_result_messages(results))
    return outcome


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
