"""A model that returns the replies you give it. Tests use it: no key, no cost, same every time."""

import copy
from collections.abc import Sequence
from typing import Any

from agent.providers.base import END, TOOL_USE, Reply, Tool, ToolCall, ToolResult


def says(text: str, stop: str = END, **values: Any) -> Reply:
    return Reply(text, [], {"role": "assistant", "content": text}, stop=stop, **values)


def calls(*requests: tuple[str, dict[str, Any]], prefix: str = "call", **values: Any) -> Reply:
    """A reply that calls tools, given as (name, arguments) pairs."""
    made = [ToolCall(f"{prefix}-{number}", name, args) for number, (name, args) in enumerate(requests, 1)]
    message = {"role": "assistant", "content": None, "tool_calls": [call.id for call in made]}
    return Reply("", made, message, stop=TOOL_USE, **values)


class FakeProvider:
    def __init__(
        self,
        replies: Sequence[Reply | BaseException] = (),
        *,
        can_trim_history: bool = True,
        models: Sequence[str] = ("fake-model",),
    ) -> None:
        self.replies = list(replies)
        self.can_trim_history = can_trim_history
        self.models = list(models)
        self.requests: list[dict[str, Any]] = []

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply:
        self.requests.append({"system": system, "history": copy.deepcopy(history), "tools": list(tools)})
        if not self.replies:
            raise AssertionError("The fake model has no reply left.")
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return copy.deepcopy(item)

    def tool_result_messages(self, results: Sequence[ToolResult]) -> list[dict[str, Any]]:
        return [
            {"role": "tool", "tool_call_id": result.call_id, "content": result.content} for result in results
        ]

    def list_models(self) -> list[str]:
        return self.models
