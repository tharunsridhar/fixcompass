import os
from pathlib import Path

import config
import pytest


@pytest.fixture(autouse=True)
def fresh_config():
    """Loading the settings changes the environment, so put it back after each test."""
    before = dict(os.environ)
    config.load.cache_clear()
    yield
    config.load.cache_clear()
    os.environ.clear()
    os.environ.update(before)


def write_settings(text):
    Path(os.environ["FIXCOMPASS_ENV_FILE"]).write_text(text, encoding="utf-8")


def test_cfg_01_no_settings_file_gives_a_clear_message():
    settings = config.load()
    assert settings.get("LLM_PROVIDER", default="groq").value == "groq"
    with pytest.raises(config.ConfigError) as caught:
        settings.github_token()
    message = str(caught.value)
    assert "was not found" in message
    assert "GITHUB_TOKEN" in message
    assert ".env.example" in message


def test_command_option_wins(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "from-terminal")
    write_settings("LLM_MODEL=from-file\n")
    setting = config.load().get("LLM_MODEL", option="from-command", default="from-default")
    assert (setting.value, setting.source) == ("from-command", "command")


def test_terminal_beats_the_file(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "from-terminal")
    write_settings("LLM_MODEL=from-file\n")
    setting = config.load().get("LLM_MODEL", default="from-default")
    assert (setting.value, setting.source) == ("from-terminal", "terminal")


def test_file_beats_the_default():
    write_settings("LLM_MODEL=from-file\n")
    setting = config.load().get("LLM_MODEL", default="from-default")
    assert (setting.value, setting.source) == ("from-file", ".env")


@pytest.mark.parametrize("text", ["LLM_MODEL=\n", ""])
def test_empty_file_value_counts_as_not_set(text):
    write_settings(text)
    setting = config.load().get("LLM_MODEL", default="from-default")
    assert (setting.value, setting.source) == ("from-default", "default")


def test_empty_terminal_value_does_not_hide_the_file(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    write_settings("LLM_MODEL=from-file\n")
    setting = config.load().get("LLM_MODEL")
    assert (setting.value, setting.source) == ("from-file", ".env")


def test_loading_twice_keeps_the_source():
    write_settings("LLM_MODEL=from-file\n")
    config.load()
    assert config.load().get("LLM_MODEL").source == ".env"


def test_github_token_is_read_from_the_file():
    write_settings("GITHUB_TOKEN=TOKEN-MARKER\n")
    assert config.load().github_token() == "TOKEN-MARKER"


def test_a_setting_never_shows_its_value():
    write_settings("GROQ_API_KEY=KEY-MARKER-123\n")
    setting = config.load().get("GROQ_API_KEY")
    assert "KEY-MARKER-123" not in repr(setting)
    assert "KEY-MARKER-123" not in str(setting)


def test_data_folders():
    folders = [config.REPOS_DIR, config.RAW_DIR, config.CACHE_DIR, config.RUNS_DIR]
    assert [folder.as_posix() for folder in folders] == [
        "data/repos",
        "data/raw",
        "data/cache",
        "data/runs",
    ]
