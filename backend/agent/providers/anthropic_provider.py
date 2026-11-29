"""Claude, through the official Anthropic SDK."""

from collections.abc import Callable, Sequence
from typing import Any

import anthropic

from agent.providers.base import (
    END,
    LENGTH,
    REFUSED,
    TOOL_USE,
    ProviderError,
    Reply,
    Tool,
    ToolCall,
    ToolResult,
    mask,
    retry_after,
)

MAX_TOKENS = 16_000
TIMEOUT_SECONDS = 600.0
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept server-side fallbacks. Others, such as Claude Haiku 5.5, are sent none.
FALLBACK_MODELS = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
)
STOPS = {"refusal": REFUSED, "tool_use": TOOL_USE, "max_tokens": LENGTH}


def tool_definition(tool: Tool) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


class AnthropicProvider:
    # Thinking blocks must go back unchanged, so old messages are never edited.
    can_trim_history = False

    def __init__(self, model: str, key: str, *, client: Any = None) -> None:
        self.model = model
        self._key = key
        self.client = client or anthropic.Anthropic(api_key=key, max_retries=0, timeout=TIMEOUT_SECONDS)

    def _send(self, work: Callable[[], Any]) -> Any:
        try:
            return work()
        except anthropic.APIStatusError as error:
            message = mask(str(error.message), self._key)
            wait = retry_after(error.response.headers)
            raise ProviderError(message, error.status_code, wait) from None
        except anthropic.APIConnectionError as error:
            raise ProviderError(f"Could not reach the model server ({type(error).__name__}).") from None
        except (anthropic.APIError, ValueError) as error:
            raise ProviderError(mask(f"Unreadable reply: {error}", self._key)) from None

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply:
        args: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": history,
        }
        if tools:
            args["tools"] = [tool_definition(tool) for tool in tools]
        if self.model in FALLBACK_MODELS:
            args.update(betas=[FALLBACK_BETA], fallbacks="default")

        def work() -> tuple[Any, Any]:
            raw = self.client.beta.messages.with_raw_response.create(**args)
            return raw.parse(), raw.headers

        response, headers = self._send(work)
        stop = STOPS.get(response.stop_reason, END)
        calls = []
        # A refused reply may hold half a tool call, so its calls are not read.
        for block in response.content if stop != REFUSED else []:
            if block.type == "tool_use":
                if isinstance(block.input, dict):
                    calls.append(ToolCall(block.id, block.name, block.input))
                else:
                    calls.append(ToolCall(block.id, block.name, {}, "The arguments were not an object."))
        return Reply(
            text="".join(block.text for block in response.content if block.type == "text"),
            tool_calls=calls,
            assistant_message={
                "role": "assistant",
                "content": [block.to_dict() for block in response.content],
            },
            input_tokens=response.usage.input_tokens or 0,
            output_tokens=response.usage.output_tokens or 0,
            model=response.model,
            stop=stop,
            headers={name.lower(): value for name, value in headers.items()},
        )

    def tool_result_messages(self, results: Sequence[ToolResult]) -> list[dict[str, Any]]:
        if not results:
            return []
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": result.call_id,
                "content": result.content,
                "is_error": result.is_error,
            }
            for result in results
        ]
        return [{"role": "user", "content": blocks}]

    def list_models(self) -> list[str]:
        return self._send(lambda: sorted(model.id for model in self.client.models.list()))
