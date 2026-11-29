"""Send one request: cache first, then the provider, with retries and limits."""

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from usage import LimitReached, Tracker

from agent.providers.base import Provider, ProviderError, Reply, Tool

MAX_WAIT_SECONDS = 300  # starting value. A longer wait means a daily limit, so the run stops.
RETRIES = 3
DAILY = re.compile(r"per day|\bTPD\b|\bRPD\b", re.IGNORECASE)
# Some services refuse the whole reply when the model writes a tool call they cannot accept.
BAD_TOOL_CALL = re.compile(
    r"tool_use_failed|tool call validation|failed to call a function|output_parse_failed|could not be parsed",
    re.IGNORECASE,
)


class FatalError(Exception):
    """Trying again cannot help: wrong key, wrong model or a request that is too large."""


class RequestTooLarge(FatalError):
    """The request holds more tokens than the provider accepts. A smaller one may work."""


class BadToolCall(Exception):
    """The service refused the reply because of the model's tool call. The next try may be fine."""


class CallFailed(Exception):
    """The request kept failing. The case is saved as provider_error and rerun later."""


def estimate_tokens(*parts: Any) -> int:
    return sum(len(json.dumps(part, ensure_ascii=False)) for part in parts) // 4


class LLM:
    def __init__(
        self,
        provider: Provider,
        identity: dict[str, Any],
        cache_dir: Path,
        *,
        run_label: str = "",
        tracker: Tracker | None = None,
        sleep: Callable[[float], None] = time.sleep,
        report: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.provider = provider
        self.identity = identity
        self.cache_dir = Path(cache_dir) / "replies"
        self.run_label = run_label
        self.tracker = tracker
        self.sleep = sleep
        self.report = report

    def cache_key(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> str:
        request = {
            **self.identity,  # provider, address, model, tool mode and temperature, never the key
            "system": system,
            "history": history,
            "tools": [asdict(tool) for tool in tools],
            "run_label": self.run_label,
        }
        text = json.dumps(request, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _cached(self, path: Path) -> Reply | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if "refused_tool_call" in data:
                raise BadToolCall(data["refused_tool_call"])
            reply = Reply.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        reply.cached = True
        return reply

    def _save(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".tmp")
        unfinished.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        unfinished.replace(path)

    def complete(self, system: str, history: list[dict[str, Any]], tools: Sequence[Tool]) -> Reply:
        path = self.cache_dir / f"{self.cache_key(system, history, tools)}.json"
        reply = self._cached(path)
        if reply is not None:
            return reply
        failures = limited = 0
        while True:
            if self.tracker:
                self.tracker.before_request(
                    estimate_tokens(system, history, [asdict(tool) for tool in tools])
                )
            try:
                reply = self.provider.complete(system, history, tools)
            except ProviderError as error:
                if self.tracker:
                    self.tracker.record(0, 0, f"error {error.status or 'connection'}")
                if error.status == 429:
                    wait = error.retry_after if error.retry_after is not None else 10.0 * 2**limited
                    limited += 1
                    if wait > MAX_WAIT_SECONDS or limited > RETRIES or DAILY.search(str(error)):
                        raise LimitReached(
                            f"The provider's limit is reached (wait {wait:.0f} seconds): {error}", wait
                        ) from None
                elif error.status is None or error.status in (408, 409) or error.status >= 500:
                    failures += 1
                    if failures > RETRIES:
                        raise CallFailed(str(error)) from None
                    wait = 2.0 ** (failures - 1)
                elif error.status == 400 and BAD_TOOL_CALL.search(str(error)):
                    self._save(path, {"refused_tool_call": str(error)})
                    raise BadToolCall(str(error)) from None
                else:
                    kind = RequestTooLarge if error.status == 413 else FatalError
                    raise kind(f"The model request was refused ({error.status}): {error}") from None
                self.report(f"{error}; trying again in {wait:.0f} seconds")
                self.sleep(wait)
                continue
            if self.tracker:
                self.tracker.record(reply.input_tokens, reply.output_tokens)
                self.tracker.update(reply.headers)
            self._save(path, reply.to_dict())
            return reply
