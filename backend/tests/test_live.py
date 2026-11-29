"""Real GitHub and real models. Run by hand: pytest -m live

Load the keys into the terminal first. A test without its key is skipped, not passed.
"""

import os

import config
import pytest
from agent.llm import LLM, FatalError
from agent.loop import run as run_agent
from agent.prompts import issue_text
from agent.providers import registry
from agent.providers.base import Tool
from importer import filters, github
from usage import limits_from_headers

pytestmark = pytest.mark.live

NUMBER = Tool(
    "report_number",
    "Report a number.",
    {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
)
ASK = [{"role": "user", "content": "Call report_number with the number 7."}]
CLOUD = [info.name for info in registry.PROVIDERS.values() if info.key_var and not info.key_optional]
needs_github = pytest.mark.skipif(not os.getenv("GITHUB_TOKEN"), reason="no GitHub token")


def chosen(name):
    info = registry.PROVIDERS[name]
    if not os.getenv(info.key_var):
        pytest.skip(f"no {info.key_var}")
    config.load.cache_clear()
    model = os.getenv("LLM_MODEL") if os.getenv("LLM_PROVIDER", "groq") == name else None
    selection = registry.select(config.load(), name, model, need_model=False)
    if not selection.model:
        pytest.skip(f"set LLM_PROVIDER={name} and LLM_MODEL to test it")
    return selection


@needs_github
def test_live_01_the_query_returns_the_fields_used():
    pr = github.pull_request("django-guardian/django-guardian", 1030, os.environ["GITHUB_TOKEN"])
    assert filters.exclusion_reason(pr) is None
    assert str(filters.base_commit(pr)).startswith("8adb911713")


@pytest.mark.parametrize("name", CLOUD)
def test_live_02_models_are_listed(name):
    selection = chosen(name)
    assert registry.create(selection).list_models()


@pytest.mark.parametrize("name", CLOUD)
def test_live_03_and_04_a_tool_call_and_the_limit_headers(name):
    selection = chosen(name)
    reply = registry.create(selection).complete("Use the tool.", ASK, [NUMBER])
    assert [call.name for call in reply.tool_calls] == ["report_number"]
    if name in ("groq", "anthropic", "openai"):
        assert limits_from_headers(name, reply.headers), sorted(reply.headers)


@needs_github
def test_live_05_one_full_run_ends_in_submitted(tmp_path):
    selection = chosen(os.getenv("LLM_PROVIDER", "groq"))
    repo = "django-guardian/django-guardian"
    pr = github.pull_request(repo, 1030, os.environ["GITHUB_TOKEN"])
    case = filters.to_case(pr)
    folder = github.clone(repo, tmp_path / "repos")
    llm = LLM(registry.create(selection), selection.identity(), tmp_path / "cache")
    outcome = run_agent(llm, str(folder), case.base_sha, issue_text(case.title, case.body)[0])
    assert outcome.status == "submitted", outcome


@pytest.mark.parametrize("name", CLOUD)
def test_live_06_a_wrong_key_gives_a_clear_message(name, tmp_path):
    good = chosen(name)
    bad = registry.Selection(good.info, good.model, good.base_url, "native", "wrong-key-0000")
    llm = LLM(registry.create(bad), bad.identity(), tmp_path / "cache")
    with pytest.raises(FatalError) as caught:
        llm.complete("Say hello.", [{"role": "user", "content": "hello"}], [])
    assert "wrong-key-0000" not in str(caught.value)


def test_live_07_a_local_server():
    name = os.getenv("LLM_PROVIDER", "")
    if name not in registry.PROVIDERS or not registry.PROVIDERS[name].local:
        pytest.skip("set LLM_PROVIDER to a local server and LLM_MODEL to test it")
    config.load.cache_clear()
    reply = registry.create(registry.select(config.load())).complete("Use the tool.", ASK, [NUMBER])
    assert reply.tool_calls
