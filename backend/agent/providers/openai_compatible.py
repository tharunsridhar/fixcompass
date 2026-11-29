"""Any service that speaks the OpenAI chat format: Groq, OpenAI, Gemini, local servers and others."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import openai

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

TIMEOUT_SECONDS = 120.0


def tool_definition(tool: Tool) -> dict[str, Any]:
    function = {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
    return {"type": "function", "function": function}


def _read_call(call: Any) -> tuple[ToolCall, dict[str, Any]]:
    """The call for the loop, and the entry to keep in the history."""
    name, text = call.function.name, call.function.arguments or "{}"
    try:
        arguments = json.loads(text)
        if not isinstance(arguments, dict):
            raise ValueError("expected a JSON object")
        parsed = ToolCall(call.id, name, arguments)
    except ValueError as error:
        parsed = ToolCall(call.id, name, {}, f"The arguments were not valid JSON: {error}")
        text = "{}"  # some services reject a history that holds broken JSON
    kept = {"id": call.id, "type": "function", "function": {"name": name, "arguments": text}}
    return parsed, kept


class OpenAICompatible:
    can_trim_history = True

    def __init__(
        self,
        model: str,
        base_url: str,
        key: str,
        temperature: float | None,
        *,
        client: Any = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._key = key
        self.client = client or openai.OpenAI(
            api_key=key, base_url=base_url, max_retries=0, timeout=TIMEOUT_SECONDS
        )

    def _send(self, work: Callable[[], Any]) -> Any:
        try:
            return work()
        except openai.APIStatusError as error:
            message = mask(str(error.message), self._key)
            wait = retry_after(error.response.headers)
            raise ProviderError(message, error.status_code, wait) from None
        except openai.APIConnectionError as error:
            raise ProviderError(f"Could not reach the model server ({type(error).__name__}).") from None
        except (openai.APIError, ValueError) as error:
            raise ProviderError(mask(f"Unreadable reply: {error}", self._key)) from None

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply:
        args: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *history],
        }
        if tools:
            args["tools"] = [tool_definition(tool) for tool in tools]
        # When the agent has only its answer left to give, the model is told to give it. Without
        # this, some models call a tool that was not offered and the whole reply is refused.
        if [tool.name for tool in tools] == ["submit"]:
            args["tool_choice"] = {"type": "function", "function": {"name": "submit"}}
        if self.temperature is not None:
            args["temperature"] = self.temperature

        def work() -> tuple[Any, Any]:
            raw = self.client.chat.completions.with_raw_response.create(**args)
            return raw.parse(), raw.headers

        response, headers = self._send(work)
        if not getattr(response, "choices", None):
            raise ProviderError("The reply holds no answer.")
        choice = response.choices[0]
        message = choice.message
        read = [_read_call(call) for call in message.tool_calls or []]
        assistant: dict[str, Any] = {"role": "assistant", "content": message.content}
        if read:
            assistant["tool_calls"] = [kept for _, kept in read]
        else:
            assistant["content"] = message.content or ""
        if getattr(message, "refusal", None) or choice.finish_reason == "content_filter":
            stop = REFUSED
        elif read:
            stop = TOOL_USE
        else:
            stop = LENGTH if choice.finish_reason == "length" else END
        usage = response.usage
        return Reply(
            text=message.content or "",
            tool_calls=[parsed for parsed, _ in read],
            assistant_message=assistant,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=response.model or self.model,
            stop=stop,
            headers={name.lower(): value for name, value in headers.items()},
        )

    def tool_result_messages(self, results: Sequence[ToolResult]) -> list[dict[str, Any]]:
        return [
            {"role": "tool", "tool_call_id": result.call_id, "content": result.content} for result in results
        ]

    def list_models(self) -> list[str]:
        return self._send(lambda: sorted(model.id for model in self.client.models.list()))
