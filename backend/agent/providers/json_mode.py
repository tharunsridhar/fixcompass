"""Tool use for models without it: the model writes one JSON object and this reads it."""

import json
from collections.abc import Sequence
from typing import Any

from agent.providers.base import REFUSED, TOOL_USE, Provider, Reply, Tool, ToolCall, ToolResult

SHAPE = '{"tool": "...", "arguments": {...}}'


def instructions(tools: Sequence[Tool]) -> str:
    listed = "\n".join(
        f"- {tool.name}: {tool.description} Arguments: {json.dumps(tool.parameters)}" for tool in tools
    )
    return (
        "\n\nTo use a tool, reply with exactly one JSON object and nothing else, in this shape:\n"
        f"{SHAPE}\nThe tools:\n{listed}"
    )


def read_call(text: str, names: set[str], number: int) -> ToolCall:
    call_id = f"json-{number}"
    try:
        data = json.loads(text.strip())
        name, arguments = data["tool"], data["arguments"]
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return ToolCall(call_id, "unreadable", {}, f"Reply with exactly one JSON object: {SHAPE}")
    if name not in names:
        return ToolCall(call_id, name, {}, f"Unknown tool {name!r}. Use one of: {', '.join(sorted(names))}")
    return ToolCall(call_id, name, arguments)


class JsonMode:
    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.can_trim_history = inner.can_trim_history
        self._sent = 0

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply:
        reply = self.inner.complete(system + instructions(tools), history, [])
        if reply.stop == REFUSED:
            return reply
        self._sent += 1
        number = sum(message.get("role") == "assistant" for message in history) + 1
        reply.tool_calls = [read_call(reply.text, {tool.name for tool in tools}, number)]
        reply.stop = TOOL_USE
        return reply

    def tool_result_messages(self, results: Sequence[ToolResult]) -> list[dict[str, Any]]:
        if not results:
            return []
        text = "\n\n".join(
            f"{'Error' if result.is_error else 'Result'} of the tool call:\n{result.content}"
            for result in results
        )
        return [{"role": "user", "content": text}]

    def list_models(self) -> list[str]:
        return self.inner.list_models()
