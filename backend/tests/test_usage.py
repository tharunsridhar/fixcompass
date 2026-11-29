from datetime import UTC, datetime, timedelta

import config
import pytest
from usage import LimitReached, Tracker, limits_from_headers, table

START = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self):
        self.now = START
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)


def settings(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    config.load.cache_clear()
    return config.load()


def tracker(tmp_path, ready, clock=None, **options):
    clock = clock or Clock()
    return Tracker(tmp_path / "usage.jsonl", "groq", "m", ready, clock=clock, sleep=clock.sleep, **options)


GROQ = {
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-remaining-requests": "948",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-tokens": "6000",
}


def test_use_01_all_headers():
    found = {
        (item.name, item.period): (item.limit, item.remaining, item.source)
        for item in limits_from_headers("groq", GROQ)
    }
    assert found == {
        ("requests", "day"): (1000, 948, "provider"),
        ("tokens", "minute"): (8000, 6000, "provider"),
    }
    claude = limits_from_headers("anthropic", {"anthropic-ratelimit-input-tokens-limit": "50"})
    assert [(item.name, item.limit, item.remaining) for item in claude] == [("input_tokens", 50, None)]


@pytest.mark.parametrize("headers", [{}, {"x-ratelimit-limit-tokens": "lots"}, {"other": "1"}])
def test_use_02_missing_or_bad_headers_stay_unknown(monkeypatch, tmp_path, headers):
    counted = tracker(tmp_path, settings(monkeypatch))
    counted.update(headers)
    assert counted.limit("tokens", "minute") == (None, "unknown")
    assert "unknown" in counted.plan(1)


def test_a_limit_you_set_wins(monkeypatch, tmp_path):
    counted = tracker(tmp_path, settings(monkeypatch, LLM_TOKENS_PER_MINUTE="500"))
    counted.update(GROQ)
    assert counted.limit("tokens", "minute") == (500, "set")
    assert counted.limit("requests", "day") == (1000, "provider")


def test_use_03_two_runs_add_up(monkeypatch, tmp_path):
    ready = settings(monkeypatch)
    tracker(tmp_path, ready).record(100, 10)
    second = tracker(tmp_path, ready)
    second.record(200, 20)
    assert second.today() == (2, 330)


def test_use_05_a_new_utc_day_starts_at_zero(monkeypatch, tmp_path):
    clock = Clock()
    counted = tracker(tmp_path, settings(monkeypatch), clock)
    counted.record(100, 10)
    clock.now = START + timedelta(hours=12, seconds=1)
    assert counted.today() == (0, 0)


def test_use_06_waits_before_the_minute_limit(monkeypatch, tmp_path):
    clock = Clock()
    counted = tracker(tmp_path, settings(monkeypatch, LLM_TOKENS_PER_MINUTE="1000"), clock)
    counted.record(700, 0)
    clock.now += timedelta(seconds=20)
    counted.before_request(200)
    assert clock.sleeps == []
    counted.before_request(400)
    assert clock.sleeps == [41]


def test_a_request_larger_than_the_minute_limit_does_not_wait_forever(monkeypatch, tmp_path):
    clock = Clock()
    counted = tracker(tmp_path, settings(monkeypatch, LLM_TOKENS_PER_MINUTE="100"), clock)
    counted.before_request(500)
    assert clock.sleeps == []


@pytest.mark.parametrize("values", [{"LLM_TOKENS_PER_DAY": "1000"}, {"LLM_REQUESTS_PER_DAY": "1"}])
def test_use_07_a_daily_limit_stops(monkeypatch, tmp_path, values):
    counted = tracker(tmp_path, settings(monkeypatch, **values))
    counted.record(900, 0)
    with pytest.raises(LimitReached, match="00:00 UTC"):
        counted.before_request(200)


def test_no_requests_left_according_to_the_provider(monkeypatch, tmp_path):
    counted = tracker(tmp_path, settings(monkeypatch))
    counted.update({"x-ratelimit-remaining-requests": "0"})
    with pytest.raises(LimitReached):
        counted.before_request(1)


def test_use_08_without_history_the_estimate_is_a_guess(monkeypatch, tmp_path):
    counted = tracker(tmp_path, settings(monkeypatch))
    assert counted.estimate(5) == (40, 200_000, "guess")
    assert "guess" in counted.plan(5)


def test_use_09_history_of_the_same_provider_and_model(monkeypatch, tmp_path):
    ready = settings(monkeypatch)
    earlier = tracker(tmp_path, ready)
    for case, tokens in (("a", 100), ("a", 300), ("b", 200)):
        earlier.case = case
        earlier.record(tokens, 0)
    other = Tracker(tmp_path / "usage.jsonl", "groq", "other", ready, clock=Clock())
    other.case = "c"
    other.record(10_000, 0)
    assert tracker(tmp_path, ready).estimate(2) == (3, 600, "counted")


def test_a_line_cut_short_is_ignored(monkeypatch, tmp_path):
    (tmp_path / "usage.jsonl").write_text('{"time": "2026', encoding="utf-8")
    assert tracker(tmp_path, settings(monkeypatch)).today() == (0, 0)


def test_the_saved_limits_block(monkeypatch, tmp_path):
    counted = tracker(tmp_path, settings(monkeypatch, LLM_TOKENS_PER_DAY="1000"))
    counted.record(100, 0)
    counted.update(GROQ)
    assert counted.limits()[-1] == {
        "name": "tokens",
        "period": "day",
        "limit": 1000,
        "remaining": 900,
        "source": "counted",
    }


def test_the_usage_table(monkeypatch, tmp_path):
    ready = settings(monkeypatch, LLM_REQUESTS_PER_DAY="10")
    assert "No model calls" in table(tmp_path / "usage.jsonl", ready, Clock())
    tracker(tmp_path, ready).record(58_000, 3_100)
    shown = table(tmp_path / "usage.jsonl", ready, Clock())
    assert "58,000" in shown and "9 requests" in shown and "cost" not in shown
    priced = settings(monkeypatch, LLM_PRICE_INPUT_PER_MTOK="1", LLM_PRICE_OUTPUT_PER_MTOK="10")
    assert "Estimated cost today from your prices: 0.0890" in table(tmp_path / "usage.jsonl", priced, Clock())


def test_calls_counted_by_another_tracker_are_included(monkeypatch, tmp_path):
    ready = settings(monkeypatch, LLM_REQUESTS_PER_DAY="1")
    first, second = tracker(tmp_path, ready), tracker(tmp_path, ready)
    second.record(1, 1)
    with pytest.raises(LimitReached):
        first.before_request(1)
