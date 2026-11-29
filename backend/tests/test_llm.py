import config
import pytest
from agent.llm import LLM, BadToolCall, CallFailed, FatalError
from agent.providers.base import ProviderError, Tool
from agent.providers.fake import FakeProvider, says
from usage import LimitReached, Tracker, read_log

IDENTITY = {"provider": "groq", "base_url": "u", "model": "m", "tool_mode": "native", "temperature": 0}
HISTORY = [{"role": "user", "content": "issue"}]
TOOLS = [Tool("t", "d", {"type": "object"})]


def llm(tmp_path, provider, sleeps=None, **options):
    sleeps = sleeps if sleeps is not None else []
    return LLM(provider, options.pop("identity", IDENTITY), tmp_path, sleep=sleeps.append, **options)


def ask(client, tools=TOOLS):
    return client.complete("sys", HISTORY, tools)


def test_llm_01_the_same_request_is_cached(tmp_path):
    provider = FakeProvider([says("one", input_tokens=5)])
    first, second = ask(llm(tmp_path, provider)), ask(llm(tmp_path, provider))
    assert (first.text, first.cached) == ("one", False)
    assert (second.text, second.cached, second.input_tokens) == ("one", True, 5)
    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"base_url": "v"},
        {"model": "n"},
        {"tool_mode": "json"},
        {"provider": "xai"},
    ],
)
def test_llm_02_a_different_setup_is_not_cached(tmp_path, change):
    provider = FakeProvider([says("one"), says("two")])
    ask(llm(tmp_path, provider))
    assert ask(llm(tmp_path, provider, identity={**IDENTITY, **change})).text == "two"


def test_llm_02_other_tools_or_run_label_are_not_cached(tmp_path):
    provider = FakeProvider([says("one"), says("two"), says("three")])
    ask(llm(tmp_path, provider))
    assert ask(llm(tmp_path, provider), tools=[]).text == "two"
    assert ask(llm(tmp_path, provider, run_label="b")).text == "three"


def test_llm_03_a_429_waits_as_told(tmp_path):
    sleeps: list[float] = []
    provider = FakeProvider([ProviderError("slow", 429, 42), says("ok")])
    assert ask(llm(tmp_path, provider, sleeps)).text == "ok"
    assert sleeps == [42]


@pytest.mark.parametrize(
    "error",
    [
        ProviderError("slow", 429, 301),
        ProviderError("limit on tokens per day (TPD)", 429, 5),
    ],
)
def test_llm_09_a_long_wait_or_daily_limit_stops_without_waiting(tmp_path, error):
    sleeps: list[float] = []
    with pytest.raises(LimitReached):
        ask(llm(tmp_path, FakeProvider([error]), sleeps))
    assert sleeps == []


def test_a_429_that_never_ends_stops(tmp_path):
    with pytest.raises(LimitReached):
        ask(llm(tmp_path, FakeProvider([ProviderError("slow", 429, 1)] * 4)))


def test_llm_04_a_500_then_success(tmp_path):
    provider = FakeProvider([ProviderError("down", 500), says("ok")])
    assert ask(llm(tmp_path, provider)).text == "ok"


def test_llm_05_four_500s_fail_the_call(tmp_path):
    sleeps: list[float] = []
    with pytest.raises(CallFailed):
        ask(llm(tmp_path, FakeProvider([ProviderError("down", 500)] * 4), sleeps))
    assert sleeps == [1, 2, 4]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_llm_06_some_errors_are_not_retried(tmp_path, status):
    provider = FakeProvider([ProviderError("no such model", status)])
    with pytest.raises(FatalError, match="no such model"):
        ask(llm(tmp_path, provider))
    assert len(provider.requests) == 1


def test_llm_07_a_lost_connection_is_retried(tmp_path):
    provider = FakeProvider([ProviderError("timeout"), ProviderError("gone"), says("ok")])
    assert ask(llm(tmp_path, provider)).text == "ok"


@pytest.mark.parametrize("text", ["{half", "", '{"text": 1}'])
def test_llm_08_a_broken_cache_file_is_rewritten(tmp_path, text):
    client = llm(tmp_path, FakeProvider([says("fresh")]))
    path = client.cache_dir / f"{client.cache_key('sys', HISTORY, TOOLS)}.json"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    assert ask(client).text == "fresh"
    assert ask(client).cached


def test_use_04_cached_replies_are_not_counted(tmp_path):
    tracker = Tracker(tmp_path / "usage.jsonl", "groq", "m", config.load())
    client = llm(tmp_path, FakeProvider([says("one", input_tokens=5, output_tokens=2)]), tracker=tracker)
    ask(client)
    ask(client)
    assert tracker.today() == (1, 7)
    assert [row["status"] for row in read_log(tmp_path / "usage.jsonl")] == ["ok"]


def test_a_refused_tool_call_is_repeated_from_the_cache(tmp_path):
    provider = FakeProvider([ProviderError("code: tool_use_failed", 400)])
    for _ in range(2):
        with pytest.raises(BadToolCall, match="tool_use_failed"):
            ask(llm(tmp_path, provider))
    assert len(provider.requests) == 1
