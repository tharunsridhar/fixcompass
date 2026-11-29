import json

import anthropic
import config
import httpx2
import openai
import pytest
from agent.providers import registry
from agent.providers.anthropic_provider import AnthropicProvider
from agent.providers.base import REFUSED, TOOL_USE, ProviderError, Tool, ToolResult
from agent.providers.fake import FakeProvider, says
from agent.providers.json_mode import JsonMode
from agent.providers.openai_compatible import OpenAICompatible

TOOL = Tool("read_file", "Read a file.", {"type": "object", "properties": {"path": {"type": "string"}}})
HISTORY = [{"role": "user", "content": "issue"}]


class Server:
    """Stands in for the model service. The real SDK builds the request and reads the reply."""

    def __init__(self, body, status=200, headers=None):
        self.body, self.status, self.headers = body, status, headers or {}
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body, headers=self.headers)

    def sent(self):
        return json.loads(self.requests[-1].content)


def openai_adapter(server, temperature=0.0, key="KEY-MARKER-123"):
    client = openai.OpenAI(
        api_key=key,
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(server)),
    )
    return OpenAICompatible("m", "https://example.test/v1", key, temperature, client=client)


def claude_adapter(server, model="claude-opus-5-5", key="KEY-MARKER-123"):
    client = anthropic.Anthropic(
        api_key=key,
        base_url="https://example.test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server)),
    )
    return AnthropicProvider(model, key, client=client)


def openai_body(*calls, content=None, finish="tool_calls"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{number}", "type": "function", "function": {"name": name, "arguments": args}}
            for number, (name, args) in enumerate(calls, 1)
        ]
    return {
        "id": "r",
        "object": "chat.completion",
        "created": 1,
        "model": "m-1",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def claude_body(*blocks, stop="tool_use"):
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": list(blocks),
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def use(number, path):
    return {"type": "tool_use", "id": f"t{number}", "name": "read_file", "input": {"path": path}}


THINKING = {"type": "thinking", "thinking": "", "signature": "sig=="}


def test_prv_01_openai_tool_definition_and_request():
    server = Server(openai_body(("read_file", '{"path": "a"}')))
    openai_adapter(server).complete("sys", HISTORY, [TOOL])
    sent = server.sent()
    assert sent["tools"] == [
        {
            "type": "function",
            "function": {"name": "read_file", "description": "Read a file.", "parameters": TOOL.parameters},
        }
    ]
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["temperature"] == 0
    assert server.requests[0].url.path == "/v1/chat/completions"


def test_no_temperature_when_it_must_not_be_sent():
    server = Server(openai_body(content="hi", finish="stop"))
    openai_adapter(server, temperature=None).complete("sys", HISTORY, [])
    assert "temperature" not in server.sent()
    assert "tools" not in server.sent()


def test_prv_01_and_07_claude_request():
    server = Server(claude_body(use(1, "a")))
    claude_adapter(server).complete("sys", HISTORY, [TOOL])
    sent = server.sent()
    assert sent["tools"] == [
        {"name": "read_file", "description": "Read a file.", "input_schema": TOOL.parameters}
    ]
    assert sent["system"] == "sys"
    assert "temperature" not in sent and "tool_choice" not in sent
    assert sent["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in server.requests[0].headers["anthropic-beta"]


def test_no_fallbacks_for_a_model_without_them():
    server = Server(claude_body({"type": "text", "text": "hi"}, stop="end_turn"))
    claude_adapter(server, "claude-haiku-5-5").complete("sys", HISTORY, [])
    assert "fallbacks" not in server.sent()


@pytest.mark.parametrize("count", [0, 1, 3])
def test_prv_02_openai_tool_calls(count):
    calls = [("read_file", json.dumps({"path": str(number)})) for number in range(count)]
    server = Server(openai_body(*calls, content=None if count else "hi"))
    reply = openai_adapter(server).complete("sys", HISTORY, [TOOL])
    assert [call.arguments for call in reply.tool_calls] == [{"path": str(n)} for n in range(count)]
    assert ("tool_calls" in reply.assistant_message) is bool(count)
    assert (reply.input_tokens, reply.output_tokens, reply.model) == (11, 7, "m-1")


@pytest.mark.parametrize("count", [0, 1, 3])
def test_prv_02_claude_tool_calls(count):
    blocks = [use(number, str(number)) for number in range(count)] or [{"type": "text", "text": "hi"}]
    server = Server(claude_body(*blocks, stop="tool_use" if count else "end_turn"))
    reply = claude_adapter(server).complete("sys", HISTORY, [TOOL])
    assert [call.arguments for call in reply.tool_calls] == [{"path": str(n)} for n in range(count)]
    assert (reply.input_tokens, reply.output_tokens) == (11, 7)


@pytest.mark.parametrize("arguments", ["{not json", '["a"]', '"a"'])
def test_prv_03_invalid_arguments_become_an_error(arguments):
    server = Server(openai_body(("read_file", arguments)))
    reply = openai_adapter(server).complete("sys", HISTORY, [TOOL])
    assert reply.tool_calls[0].error and reply.tool_calls[0].arguments == {}
    assert reply.assistant_message["tool_calls"][0]["function"]["arguments"] == "{}"


RESULTS = [ToolResult("c1", "one"), ToolResult("c2", "two", is_error=True)]


def test_prv_04_openai_gets_one_message_for_each_result():
    messages = openai_adapter(Server({})).tool_result_messages(RESULTS)
    assert messages == [
        {"role": "tool", "tool_call_id": "c1", "content": "one"},
        {"role": "tool", "tool_call_id": "c2", "content": "two"},
    ]


def test_prv_05_claude_gets_one_message_with_all_results():
    messages = claude_adapter(Server({})).tool_result_messages(RESULTS)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert [block["tool_use_id"] for block in messages[0]["content"]] == ["c1", "c2"]
    assert [block["is_error"] for block in messages[0]["content"]] == [False, True]


def test_prv_06_thinking_blocks_are_returned_unchanged():
    server = Server(claude_body(THINKING, use(1, "a")))
    adapter = claude_adapter(server)
    reply = adapter.complete("sys", HISTORY, [TOOL])
    assert reply.assistant_message["content"][0] == THINKING
    history = [*HISTORY, reply.assistant_message, *adapter.tool_result_messages([ToolResult("t1", "x")])]
    adapter.complete("sys", history, [TOOL])
    assert server.sent()["messages"][1]["content"][0] == THINKING
    assert adapter.can_trim_history is False


def test_prv_08_claude_refusal():
    server = Server(claude_body(use(1, "a"), stop="refusal"))
    reply = claude_adapter(server).complete("sys", HISTORY, [TOOL])
    assert reply.stop == REFUSED and reply.tool_calls == []


def test_prv_08_openai_content_filter():
    server = Server(openai_body(content="", finish="content_filter"))
    assert openai_adapter(server).complete("sys", HISTORY, [TOOL]).stop == REFUSED


@pytest.mark.parametrize("make", [openai_adapter, claude_adapter])
def test_sec_02_an_error_that_repeats_the_key_is_masked(make):
    body = {"error": {"message": "bad key KEY-MARKER-123", "type": "x"}, "type": "error"}
    with pytest.raises(ProviderError) as caught:
        make(Server(body, 429, {"retry-after": "9"})).complete("sys", HISTORY, [])
    assert "KEY-MARKER-123" not in str(caught.value)
    assert (caught.value.status, caught.value.retry_after) == (429, 9.0)


@pytest.mark.parametrize("make", [openai_adapter, claude_adapter])
def test_a_connection_failure_has_no_status(make):
    def refuse(request):
        raise httpx2.ConnectError("no route")

    with pytest.raises(ProviderError) as caught:
        make(refuse).complete("sys", HISTORY, [])
    assert caught.value.status is None


def test_models_are_listed():
    body = {
        "object": "list",
        "data": [{"id": name, "object": "model", "created": 1, "owned_by": "x"} for name in ("b", "a")],
    }
    assert openai_adapter(Server(body)).list_models() == ["a", "b"]


def settings(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    config.load.cache_clear()
    return config.load()


def test_prv_09_every_name_has_an_adapter_and_an_address():
    for info in registry.PROVIDERS.values():
        assert info.adapter in ("openai_compatible", "anthropic", "fake")
        if info.adapter == "openai_compatible" and info.name != "custom":
            assert info.base_url.startswith(("https://", "http://localhost"))


def test_cfg_02_option_then_terminal_then_file_then_default(monkeypatch, tmp_path):
    import os
    from pathlib import Path

    Path(os.environ["FIXCOMPASS_ENV_FILE"]).write_text(
        "LLM_PROVIDER=openrouter\nLLM_MODEL=file-model\nOPENROUTER_API_KEY=k\nGROQ_API_KEY=k\n",
        encoding="utf-8",
    )
    assert registry.select(config.load()).model == "file-model"
    chosen = registry.select(settings(monkeypatch, LLM_MODEL="terminal-model"))
    assert (chosen.info.name, chosen.model) == ("openrouter", "terminal-model")
    chosen = registry.select(config.load(), "groq", "option-model")
    assert (chosen.info.name, chosen.model) == ("groq", "option-model")


def test_the_default_is_groq_with_its_model(monkeypatch):
    chosen = registry.select(settings(monkeypatch, GROQ_API_KEY="k"))
    assert (chosen.info.name, chosen.model) == ("groq", "qwen/qwen3.8-27b")


def test_another_provider_does_not_get_the_configured_model(monkeypatch):
    ready = settings(monkeypatch, LLM_PROVIDER="groq", LLM_MODEL="qwen", ANTHROPIC_API_KEY="k")
    assert registry.select(ready, "anthropic").model == "claude-opus-5-5"


@pytest.mark.parametrize("name", ["groq", "anthropic", "openai", "gemini", "openrouter", "xai"])
def test_cfg_03_a_missing_key_is_named(monkeypatch, name):
    with pytest.raises(config.ConfigError) as caught:
        registry.select(settings(monkeypatch), name, "m")
    assert registry.PROVIDERS[name].key_var in str(caught.value)
    assert "python -m cli setup" in str(caught.value)


def test_cfg_04_an_unknown_provider_lists_the_names(monkeypatch):
    with pytest.raises(config.ConfigError, match="groq, anthropic"):
        registry.select(settings(monkeypatch), "nobody")


@pytest.mark.parametrize("name", ["ollama", "lmstudio", "llamacpp", "vllm"])
def test_cfg_05_a_local_provider_needs_no_key(monkeypatch, name):
    chosen = registry.select(settings(monkeypatch), name, "m")
    assert chosen.key == "" and chosen.base_url.startswith("http://localhost")
    assert isinstance(registry.create(chosen), OpenAICompatible)


def test_prv_10_the_address_setting_is_only_for_local_and_custom(monkeypatch):
    ready = settings(monkeypatch, LLM_BASE_URL="http://elsewhere.test/v1", GROQ_API_KEY="k")
    assert registry.select(ready).base_url == "https://api.groq.com/openai/v1"
    assert registry.select(ready, "ollama", "m").base_url == "http://elsewhere.test/v1"
    assert registry.select(ready, "custom", "m").base_url == "http://elsewhere.test/v1"


def test_custom_needs_an_address(monkeypatch):
    with pytest.raises(config.ConfigError, match="LLM_BASE_URL"):
        registry.select(settings(monkeypatch), "custom", "m")


def test_changing_the_provider_picks_the_other_adapter(monkeypatch):
    ready = settings(monkeypatch, LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="k")
    assert isinstance(registry.create(registry.select(ready)), AnthropicProvider)


def test_tool_mode(monkeypatch):
    ready = settings(monkeypatch, GROQ_API_KEY="k", LLM_TOOL_MODE="json")
    assert isinstance(registry.create(registry.select(ready)), JsonMode)
    with pytest.raises(config.ConfigError, match="native, json"):
        registry.select(settings(monkeypatch, LLM_TOOL_MODE="xml"))


def test_the_selection_never_shows_the_key(monkeypatch):
    chosen = registry.select(settings(monkeypatch, GROQ_API_KEY="KEY-MARKER-123"))
    assert "KEY-MARKER-123" not in repr(chosen) + str(chosen.identity())


def json_reply(text):
    return JsonMode(FakeProvider([says(text)])).complete("sys", HISTORY, [TOOL])


def test_jsm_01_a_good_reply_is_a_tool_call():
    reply = json_reply('{"tool": "read_file", "arguments": {"path": "a"}}')
    assert reply.stop == TOOL_USE
    call = reply.tool_calls[0]
    assert (call.name, call.arguments, call.error) == ("read_file", {"path": "a"}, None)


@pytest.mark.parametrize(
    "text",
    [
        'Sure! {"tool": "read_file", "arguments": {}}',
        "I think it is a.py",
        '{"tool": "read_file"}',
        '{"tool": "delete_all", "arguments": {}}',
        "[]",
    ],
)
def test_jsm_02_other_replies_get_one_error(text):
    reply = json_reply(text)
    assert len(reply.tool_calls) == 1 and reply.tool_calls[0].error


def test_json_mode_sends_tools_in_the_prompt_and_results_as_user_messages():
    inner = FakeProvider([says("x")])
    adapter = JsonMode(inner)
    adapter.complete("sys", HISTORY, [TOOL])
    assert inner.requests[0]["tools"] == []
    assert "read_file" in inner.requests[0]["system"]
    assert adapter.tool_result_messages([ToolResult("json-1", "text")])[0]["role"] == "user"


SUBMIT_TOOL = Tool("submit", "Answer.", {"type": "object"})


def test_the_answer_is_required_when_it_is_the_only_tool():
    server = Server(openai_body(("submit", "{}")))
    openai_adapter(server).complete("sys", HISTORY, [SUBMIT_TOOL])
    assert server.sent()["tool_choice"] == {"type": "function", "function": {"name": "submit"}}


@pytest.mark.parametrize("tools", [[TOOL], [TOOL, SUBMIT_TOOL], []])
def test_no_tool_is_required_otherwise(tools):
    server = Server(openai_body(content="hi", finish="stop"))
    openai_adapter(server).complete("sys", HISTORY, tools)
    assert "tool_choice" not in server.sent()


def test_claude_is_never_told_which_tool_to_call():
    server = Server(claude_body(use(1, "a")))
    claude_adapter(server).complete("sys", HISTORY, [SUBMIT_TOOL])
    assert "tool_choice" not in server.sent()
