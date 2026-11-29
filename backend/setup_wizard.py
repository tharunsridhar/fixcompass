"""`setup` writes the settings file. `doctor` checks that the setup works. Neither shows a key."""

import getpass
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import config
from agent.providers import registry
from agent.providers.base import ProviderError, Tool
from importer import github

MENU = (
    ("groq", "Groq"),
    ("anthropic", "Claude"),
    ("openai", "OpenAI"),
    ("gemini", "Gemini"),
    ("openrouter", "OpenRouter"),
    ("xai", "Grok"),
    ("ollama", "Ollama"),
    ("lmstudio", "LM Studio"),
    ("llamacpp", "llama.cpp"),
    ("vllm", "vLLM"),
    ("custom", "Another OpenAI-compatible address"),
)
CHECK_TOOL = Tool(
    "report_number",
    "Report the number you were asked to report.",
    {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
)


def write_settings(path: Path, values: dict[str, str]) -> None:
    """Set the given names in the settings file and keep every other line."""
    for name, value in values.items():
        if "\n" in value or "\r" in value or "'" in value:
            raise config.ConfigError(f"The value for {name} holds a character that cannot be saved.")
    lines = path.read_text(encoding="utf-8").split("\n") if path.is_file() else []
    if lines and lines[-1] == "":
        lines.pop()
    waiting = dict(values)
    for position, line in enumerate(lines):
        found = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if found and found.group(1) in values:
            name = found.group(1)
            lines[position] = _line(name, values[name])
            waiting.pop(name, None)
    lines += [_line(name, value) for name, value in waiting.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    unfinished.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    unfinished.replace(path)


def _line(name: str, value: str) -> str:
    return f"{name}='{value}'" if re.search(r"[\s#\"]", value) else f"{name}={value}"


def _saved_value(path: Path, name: str) -> str:
    from dotenv import dotenv_values

    return dotenv_values(path).get(name) or ""


def run_setup(
    env_file: Path,
    *,
    ask: Callable[[str], str] = input,
    secret: Callable[[str], str] = getpass.getpass,
    say: Callable[[str], None] = print,
    list_models: Callable[[registry.Selection], list[str]] | None = None,
) -> bool:
    """Ask the questions, then write the file once. Stopping halfway changes nothing."""
    say("Where does your model run?")
    for number, (_, label) in enumerate(MENU, start=1):
        say(f"  {number}) {label}")
    choice = ask("Number: ").strip()
    while not (choice.isdigit() and 1 <= int(choice) <= len(MENU)):
        choice = ask(f"Type a number from 1 to {len(MENU)}: ").strip()
    info = registry.get_info(MENU[int(choice) - 1][0])

    values = {"LLM_PROVIDER": info.name}
    base_url = info.base_url
    if info.takes_address:
        default = _saved_value(env_file, "LLM_BASE_URL") or info.base_url
        base_url = ask(f"Address of the server [{default}]: ").strip() or default
        if not base_url:
            raise config.ConfigError("A server address is needed.")
        values["LLM_BASE_URL"] = base_url
    key = ""
    if info.key_var:
        optional = " (press Enter if none)" if info.key_optional else ""
        key = secret(f"{info.key_var}{optional}: ").strip()
        if key:
            values[info.key_var] = key
        else:
            key = _saved_value(env_file, info.key_var)
        if not key and not info.key_optional:
            raise config.ConfigError(f"{info.name} needs {info.key_var}.")

    selection = registry.Selection(info, info.default_model, base_url, "native", key)
    fetch = list_models or (lambda chosen: registry.create(chosen).list_models())
    try:
        models = fetch(selection)
    except ProviderError as error:
        say(f"Could not list the models: {error}")
        models = []
    for number, name in enumerate(models, start=1):
        say(f"  {number}) {name}")
    default = info.default_model
    hint = f" [{default}]" if default else ""
    answer = ask(f"Model number or name{hint}: " if models else f"Model name{hint}: ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(models):
        answer = models[int(answer) - 1]
    values["LLM_MODEL"] = answer or default
    if not values["LLM_MODEL"]:
        raise config.ConfigError("A model name is needed.")

    for name in list(values):
        old = _saved_value(env_file, name)
        if old and old != values[name]:
            if ask(f"Replace the saved {name}? [y/N]: ").strip().lower() != "y":
                del values[name]
    if values:
        write_settings(env_file, values)
        say(f"Saved {', '.join(values)} in {env_file}")
    else:
        say("Nothing changed.")
    return bool(values)


def doctor(
    settings: config.Config,
    provider: str | None = None,
    model: str | None = None,
    *,
    say: Callable[[str], None] = print,
    run: Callable[..., Any] = subprocess.run,
    github_post: Callable[..., Any] | None = None,
    create: Callable[[registry.Selection], Any] = registry.create,
) -> bool:
    """One line for each check, with how to fix a failure. True if every check passes."""
    passed = True

    def check(ok: bool, text: str) -> bool:
        nonlocal passed
        passed = passed and ok
        say(f"{'[ok]  ' if ok else '[fail]'} {text}")
        return ok

    def source(name: str, option: str | None = None) -> str:
        return settings.get(name, option).source

    try:
        found = run(["git", "--version"], capture_output=True).returncode == 0
    except OSError:
        found = False
    check(found, "Git found" if found else "Git not found. Install it from git-scm.com")

    try:
        token = settings.github_token()
        extra = {"post": github_post} if github_post else {}
        github.graphql("query { rateLimit { remaining } }", {}, token, sleep=lambda seconds: None, **extra)
        check(True, f"GitHub token works (from {source('GITHUB_TOKEN')})")
    except (config.ConfigError, github.GitHubError) as error:
        check(False, f"GitHub token: {error}")

    try:
        selection = registry.select(settings, provider, model)
    except config.ConfigError as error:
        check(False, str(error))
        return False
    name = selection.info.name
    say(f"       LLM_PROVIDER={name} (from {source('LLM_PROVIDER', provider)})")
    say(f"       LLM_MODEL={selection.model} (from {source('LLM_MODEL', model)})")
    say(f"       LLM_TOOL_MODE={selection.tool_mode} (from {source('LLM_TOOL_MODE')})")
    if selection.key:
        say(f"       {selection.info.key_var} is set (from {source(selection.info.key_var)})")
    if selection.info.takes_address:
        say(f"       address {selection.base_url} (from {source('LLM_BASE_URL')})")

    adapter = create(selection)
    try:
        models: Sequence[str] = adapter.list_models()
        check(True, f"Provider {name} reachable")
    except ProviderError as error:
        check(False, f"Provider {name}: {error}. Check the key, the address and the network")
        return False
    listed = selection.model in models
    check(
        listed,
        f"Model {selection.model} listed"
        if listed
        else f"Model {selection.model} is not listed. See: python -m cli models",
    )
    try:
        reply = adapter.complete(
            "You are testing tool calls.",
            [{"role": "user", "content": "Call the report_number tool with the number 7."}],
            [CHECK_TOOL],
        )
    except ProviderError as error:
        check(False, f"Tool calling: {error}")
        return False
    works = any(call.name == CHECK_TOOL.name and not call.error for call in reply.tool_calls)
    advice = (
        "model answered in text. Set LLM_TOOL_MODE=json or pick another model"
        if selection.tool_mode == "native"
        else "the model did not write the expected JSON. Pick another model"
    )
    check(works, "Tool calling works" if works else f"Tool calling: {advice}")
    return passed
