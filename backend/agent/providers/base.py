"""The shape every model adapter follows."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

# Why a reply ended.
TOOL_USE, END, REFUSED, LENGTH = "tool_use", "end", "refused", "length"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    error: str | None = None  # set when the arguments could not be read


@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]  # in the provider's own format, to put back into the history
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    stop: str = END
    headers: dict[str, str] = field(default_factory=dict)
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        del data["headers"], data["cached"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Reply":
        calls = [ToolCall(**call) for call in data["tool_calls"]]
        return cls(**{**data, "tool_calls": calls})


class ProviderError(Exception):
    """A model request failed. The message never holds a key."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class Provider(Protocol):
    can_trim_history: bool

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply: ...

    def tool_result_messages(self, results: Sequence[ToolResult]) -> list[dict[str, Any]]: ...

    def list_models(self) -> list[str]: ...


def mask(text: str, *secrets: str) -> str:
    for secret in secrets:
        if len(secret) >= 4:
            text = text.replace(secret, "[key]")
    return text


def retry_after(headers: Any) -> float | None:
    try:
        return max(float(headers.get("retry-after")), 0.0)
    except (TypeError, ValueError):
        return None
