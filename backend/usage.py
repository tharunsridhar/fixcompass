"""What has been used, what is expected and what is left.

Every number carries its source: "provider" (reply headers), "counted" (added up here) or
"set" (a limit written in the settings). Anything else is "unknown".
"""

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import config

GUESS_REQUESTS, GUESS_TOKENS = 8, 40_000  # for one case, when there is no history
SET_LIMITS = {
    ("tokens", "minute"): "LLM_TOKENS_PER_MINUTE",
    ("tokens", "day"): "LLM_TOKENS_PER_DAY",
    ("requests", "day"): "LLM_REQUESTS_PER_DAY",
}


class LimitReached(Exception):
    """A usage limit stops the run for now. What is finished stays saved."""

    def __init__(self, message: str, wait: float | None = None) -> None:
        super().__init__(message)
        self.wait = wait  # seconds the provider asked for, if it said


@dataclass
class Limit:
    name: str  # "requests", "tokens", "input_tokens" or "output_tokens"
    period: str  # "minute", "day" or "unknown"
    limit: int | None
    remaining: int | None
    source: str


def _number(headers: Mapping[str, str], name: str) -> int | None:
    value = str(headers.get(name, ""))
    return int(value) if value.isdigit() else None


def limits_from_headers(provider: str, headers: Mapping[str, str]) -> list[Limit]:
    if provider == "anthropic":
        kinds = ("requests", "tokens", "input-tokens", "output-tokens")
        names = [
            (kind, f"anthropic-ratelimit-{kind}-limit", f"anthropic-ratelimit-{kind}-remaining", "minute")
            for kind in kinds
        ]
    else:
        # Groq documents requests as a daily figure and tokens as a per minute figure.
        periods = {"requests": "day", "tokens": "minute"} if provider == "groq" else {}
        names = [
            (kind, f"x-ratelimit-limit-{kind}", f"x-ratelimit-remaining-{kind}", periods.get(kind, "unknown"))
            for kind in ("requests", "tokens")
        ]
    found = []
    for kind, limit_name, remaining_name, period in names:
        limit, remaining = _number(headers, limit_name), _number(headers, remaining_name)
        if limit is not None or remaining is not None:
            found.append(Limit(kind.replace("-", "_"), period, limit, remaining, "provider"))
    return found


def _now() -> datetime:
    return datetime.now(UTC)


def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        try:
            row = json.loads(line)
            datetime.fromisoformat(row["time"])
            row["input_tokens"] + row["output_tokens"], row["provider"], row["model"]
        except (ValueError, KeyError, TypeError):
            continue  # a line cut short by a stopped run
        rows.append(row)
    return rows


class Tracker:
    """Counts the calls made with one provider and model, and holds them to the known limits."""

    def __init__(
        self,
        path: Path,
        provider: str,
        model: str,
        settings: config.Config,
        *,
        clock: Callable[[], datetime] = _now,
        sleep: Callable[[float], None] = time.sleep,
        report: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.path, self.provider, self.model = Path(path), provider, model
        self.clock, self.sleep, self.report = clock, sleep, report
        self.run_id = ""
        self.case = ""
        self.provider_limits: list[Limit] = []
        self.set_limits: dict[tuple[str, str], int] = {}
        for kind, name in SET_LIMITS.items():
            value = settings.get(name).value.replace(",", "").replace("_", "")
            if value.isdigit():
                self.set_limits[kind] = int(value)
        self.refresh()

    def refresh(self) -> None:
        """Read the log again, so calls counted elsewhere are included."""
        mine = (self.provider, self.model)
        self.rows = [row for row in read_log(self.path) if (row["provider"], row["model"]) == mine]

    def record(self, input_tokens: int, output_tokens: int, status: str = "ok") -> None:
        """Add one real call. Replies from the cache cost nothing and are not recorded."""
        row = {
            "time": self.clock().isoformat(),
            "provider": self.provider,
            "model": self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "run_id": self.run_id,
            "case": self.case,
            "status": status,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        self.rows.append(row)

    def update(self, headers: Mapping[str, str]) -> None:
        found = limits_from_headers(self.provider, headers)
        if found:
            self.provider_limits = found

    def _since(self, start: datetime) -> list[dict[str, Any]]:
        return [row for row in self.rows if datetime.fromisoformat(row["time"]) >= start]

    def today(self) -> tuple[int, int]:
        """(requests, tokens) since 00:00 UTC. A provider may reset at another time."""
        rows = self._since(self.clock().replace(hour=0, minute=0, second=0, microsecond=0))
        return len(rows), sum(row["input_tokens"] + row["output_tokens"] for row in rows)

    def minute(self) -> list[dict[str, Any]]:
        return self._since(self.clock() - timedelta(seconds=60))

    def limit(self, name: str, period: str) -> tuple[int | None, str]:
        """The limit in force and where it comes from. A limit you set wins over the provider's."""
        if (name, period) in self.set_limits:
            return self.set_limits[name, period], "set"
        for item in self.provider_limits:
            if (item.name, item.period) == (name, period) and item.limit is not None:
                return item.limit, "provider"
        return None, "unknown"

    def before_request(self, tokens: int) -> None:
        """Wait before passing the minute limit. Stop when a daily limit is reached."""
        self.refresh()
        requests, used = self.today()
        daily_requests, _ = self.limit("requests", "day")
        daily_tokens, _ = self.limit("tokens", "day")
        provider_left = [
            item.remaining for item in self.provider_limits if (item.name, item.period) == ("requests", "day")
        ]
        if (daily_requests is not None and requests >= daily_requests) or provider_left == [0]:
            raise LimitReached("The daily request limit is reached. Continue after 00:00 UTC.")
        if daily_tokens is not None and used + tokens > daily_tokens:
            raise LimitReached(
                f"The next request would pass the daily limit of {daily_tokens:,} tokens "
                f"({used:,} used today). Continue after 00:00 UTC."
            )
        per_minute, _ = self.limit("tokens", "minute")
        if per_minute is None or tokens > per_minute:
            return  # unknown, or too large to ever fit: the provider's reply will say so
        while True:
            recent = self.minute()
            if sum(row["input_tokens"] + row["output_tokens"] for row in recent) + tokens <= per_minute:
                return
            oldest = min(datetime.fromisoformat(row["time"]) for row in recent)
            wait = max((oldest + timedelta(seconds=60) - self.clock()).total_seconds(), 0) + 1
            self.report(f"waiting {wait:.0f} seconds for the limit of {per_minute:,} tokens a minute")
            self.sleep(wait)

    def limits(self) -> list[dict[str, Any]]:
        """The block saved with each run."""
        _, used = self.today()
        result = [asdict(item) for item in self.provider_limits]
        limit, _ = self.limit("tokens", "day")
        remaining = None if limit is None else max(limit - used, 0)
        result.append(asdict(Limit("tokens", "day", limit, remaining, "counted")))
        return result

    def step_line(self, case: str, step: str, tool: str, run_tokens: int) -> str:
        minute = sum(row["input_tokens"] + row["output_tokens"] for row in self.minute())
        per_minute = self.limit("tokens", "minute")[0]
        per_day = self.limit("tokens", "day")[0]

        def of(limit: int | None) -> str:
            return "unknown" if limit is None else f"{limit:,}"

        return (
            f"{case}  {step}  {tool} | run {run_tokens:,} tok | this minute {minute:,} of "
            f"{of(per_minute)} | today {self.today()[1]:,} of {of(per_day)}"
        )

    def estimate(self, cases: int) -> tuple[int, int, str]:
        """Expected (requests, tokens) for this many cases, and "counted" or "guess"."""
        groups: dict[tuple[str, str], list[int]] = {}
        for row in self.rows:
            if row["status"] == "ok" and row.get("case"):
                groups.setdefault((row.get("run_id", ""), row["case"]), []).append(
                    row["input_tokens"] + row["output_tokens"]
                )
        if not groups:
            return GUESS_REQUESTS * cases, GUESS_TOKENS * cases, "guess"
        requests = sum(len(tokens) for tokens in groups.values()) / len(groups)
        tokens = sum(sum(values) for values in groups.values()) / len(groups)
        return round(requests * cases), round(tokens * cases), "counted"

    def plan(self, cases: int) -> str:
        requests, tokens, kind = self.estimate(cases)
        used_requests, used_tokens = self.today()

        def shown(name: str, period: str) -> str:
            limit, source = self.limit(name, period)
            return "unknown" if limit is None else f"{limit:,} ({source})"

        lines = [
            f"Plan: {cases} cases with {self.provider} / {self.model}",
            f"{'':<10}{f'expected ({kind})':>20}{'used today (counted)':>24}   limit a day",
            f"{'requests':<10}{requests:>20,}{used_requests:>24,}   {shown('requests', 'day')}",
            f"{'tokens':<10}{tokens:>20,}{used_tokens:>24,}   {shown('tokens', 'day')}",
        ]
        per_minute = self.limit("tokens", "minute")[0]
        if per_minute:
            lines.append(f"time at {per_minute:,} tokens a minute: at least {tokens // per_minute} minutes")
        daily = self.limit("tokens", "day")[0]
        if daily is not None and tokens > daily - used_tokens:
            fit = max(daily - used_tokens, 0) * cases // max(tokens, 1)
            lines.append(
                "Warning: expected tokens are more than what is left today. "
                f"About {fit} of {cases} cases fit."
            )
        return "\n".join(lines)


def table(path: Path, settings: config.Config, clock: Callable[[], datetime] = _now) -> str:
    """Everything counted today, one line for each provider and model."""
    pairs = sorted({(row["provider"], row["model"]) for row in read_log(path)})
    if not pairs:
        return "No model calls have been counted yet."
    header = (
        f"{'provider':<11}{'model':<28}{'requests':>9}{'input tok':>11}{'output tok':>12}"
        f"  {'limit left today':<22}source"
    )
    lines = ["Today (since 00:00 UTC), counted by this tool:", header]
    prices = [settings.get(name).value for name in ("LLM_PRICE_INPUT_PER_MTOK", "LLM_PRICE_OUTPUT_PER_MTOK")]
    cost = 0.0
    for provider, model in pairs:
        tracker = Tracker(path, provider, model, settings, clock=clock)
        start = clock().replace(hour=0, minute=0, second=0, microsecond=0)
        rows = tracker._since(start)
        incoming = sum(row["input_tokens"] for row in rows)
        outgoing = sum(row["output_tokens"] for row in rows)
        left, source = "unknown", "unknown"
        for name, used in (("tokens", incoming + outgoing), ("requests", len(rows))):
            limit, where = tracker.limit(name, "day")
            if limit is not None:
                left, source = f"{max(limit - used, 0):,} {name}", where
                break
        lines.append(
            f"{provider:<11}{model:<28}{len(rows):>9,}{incoming:>11,}{outgoing:>12,}  {left:<22}{source}"
        )
        try:
            cost += incoming / 1e6 * float(prices[0]) + outgoing / 1e6 * float(prices[1])
        except ValueError:
            cost = float("nan")
    if all(prices) and cost == cost:
        lines.append(f"Estimated cost today from your prices: {cost:.4f}")
    return "\n".join(lines)
