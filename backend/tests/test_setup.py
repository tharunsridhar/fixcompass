import os
from pathlib import Path
from types import SimpleNamespace

import config
import pytest
import setup_wizard
from agent.providers.base import ProviderError
from agent.providers.fake import FakeProvider, calls, says


def env_file():
    return Path(os.environ["FIXCOMPASS_ENV_FILE"])


def run(answers, key="KEY-MARKER-123", models=("a", "b"), output=None):
    answers = iter(answers)
    output = output if output is not None else []

    def listing(selection):
        if isinstance(models, Exception):
            raise models
        return list(models)

    return setup_wizard.run_setup(
        env_file(),
        ask=lambda question: next(answers),
        secret=lambda question: key,
        say=output.append,
        list_models=listing,
    )


def test_set_01_scripted_answers_write_the_file():
    run(["2", "2"])
    assert env_file().read_text(encoding="utf-8") == (
        "LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=KEY-MARKER-123\nLLM_MODEL=b\n"
    )


def test_a_local_server_asks_for_the_address():
    run(["7", "", "1"])
    text = env_file().read_text(encoding="utf-8")
    assert "LLM_BASE_URL=http://localhost:11434/v1" in text and "KEY" not in text


def test_set_02_asks_before_replacing_and_keeps_other_lines():
    env_file().write_text("# mine\nGITHUB_TOKEN=t\nLLM_PROVIDER=groq\nLLM_MODEL=old\n", encoding="utf-8")
    run(["2", "1", "y", "n"])
    assert env_file().read_text(encoding="utf-8") == (
        "# mine\nGITHUB_TOKEN=t\nLLM_PROVIDER=anthropic\nLLM_MODEL=old\nANTHROPIC_API_KEY=KEY-MARKER-123\n"
    )


def test_set_03_the_key_is_never_printed():
    output: list[str] = []
    run(["1", "1"], output=output)
    assert "KEY-MARKER-123" not in "\n".join(output)


def test_set_04_a_failed_list_allows_typing_a_name():
    run(["1", "my-model"], models=ProviderError("offline"))
    assert "LLM_MODEL=my-model" in env_file().read_text(encoding="utf-8")


def test_set_05_stopping_halfway_changes_nothing():
    env_file().write_text("LLM_MODEL=old\n", encoding="utf-8")

    def stop(question):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        setup_wizard.run_setup(env_file(), ask=stop, secret=stop, say=lambda line: None)
    assert env_file().read_text(encoding="utf-8") == "LLM_MODEL=old\n"


def test_a_saved_value_that_needs_quotes_reads_back(tmp_path):
    from dotenv import dotenv_values

    setup_wizard.write_settings(tmp_path / "e", {"LLM_MODEL": "a model #2"})
    assert dotenv_values(tmp_path / "e")["LLM_MODEL"] == "a model #2"
    with pytest.raises(config.ConfigError):
        setup_wizard.write_settings(tmp_path / "e", {"LLM_MODEL": "two\nlines"})


class Response:
    def __init__(self, status, body):
        self.status_code, self.body, self.headers = status, body, {}

    def json(self):
        return self.body


def good_post(url, **request):
    return Response(200, {"data": {"rateLimit": {"remaining": 1}}})


def check(monkeypatch, provider=None, post=good_post, git=0, values=None):
    values = {"GITHUB_TOKEN": "TOKEN-MARKER", "GROQ_API_KEY": "KEY-MARKER-123"} if values is None else values
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    config.load.cache_clear()
    provider = provider or FakeProvider(
        [calls(("report_number", {"number": 7}))], models=["qwen/qwen3.8-27b"]
    )
    output: list[str] = []
    ok = setup_wizard.doctor(
        config.load(),
        say=output.append,
        github_post=post,
        create=lambda selection: provider,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=git),
    )
    return ok, "\n".join(output)


def test_doctor_passes(monkeypatch):
    ok, output = check(monkeypatch)
    assert ok and "[fail]" not in output and "Tool calling works" in output


def test_doc_02_each_source_is_shown_and_no_key(monkeypatch):
    env_file().write_text("LLM_MODEL=qwen/qwen3.8-27b\n", encoding="utf-8")
    ok, output = check(monkeypatch)
    assert "LLM_PROVIDER=groq (from default)" in output
    assert "(from .env)" in output and "GROQ_API_KEY is set (from terminal)" in output
    assert "KEY-MARKER-123" not in output and "TOKEN-MARKER" not in output


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"git": 1}, "Install it"),
        ({"values": {"GROQ_API_KEY": "k"}}, "GITHUB_TOKEN is not set"),
        ({"post": lambda url, **request: Response(401, {})}, "401"),
        ({"values": {"GITHUB_TOKEN": "t"}}, "python -m cli setup"),
        ({"provider": FakeProvider([says("seven")], models=["qwen/qwen3.8-27b"])}, "LLM_TOOL_MODE=json"),
        ({"provider": FakeProvider([calls(("report_number", {}))], models=["x"])}, "python -m cli models"),
    ],
)
def test_doc_01_each_failure_says_how_to_fix_it(monkeypatch, options, expected):
    ok, output = check(monkeypatch, **options)
    assert not ok and expected in output


def test_doctor_when_the_provider_cannot_be_reached(monkeypatch):
    class Down(FakeProvider):
        def list_models(self):
            raise ProviderError("offline")

    ok, output = check(monkeypatch, provider=Down())
    assert not ok and "Check the key" in output
