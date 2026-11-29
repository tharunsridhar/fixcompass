"""Settings and folder paths.

Order for every setting: command option, then a variable already set in the terminal,
then the settings file, then the default. An empty value counts as not set.
"""

import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

DATA_DIR = Path("data")
REPOS_DIR = DATA_DIR / "repos"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = DATA_DIR / "runs"
CASES_FILE = DATA_DIR / "cases.jsonl"
REJECTED_FILE = DATA_DIR / "rejected.jsonl"
USAGE_FILE = DATA_DIR / "usage.jsonl"
RULES_FILE = DATA_DIR / "rules.jsonl"
RULE_SETS_FILE = DATA_DIR / "rule_sets.jsonl"


class ConfigError(Exception):
    """A setting is missing or wrong."""


@dataclass(frozen=True)
class Setting:
    value: str = field(repr=False)  # may be a key, so it is never shown
    source: str  # "command", "terminal", ".env" or "default"


@dataclass(frozen=True)
class Config:
    env_file: Path
    from_terminal: frozenset[str]

    def get(self, name: str, option: str | None = None, default: str = "") -> Setting:
        if option:
            return Setting(option, "command")
        value = os.environ.get(name, "")
        if value:
            return Setting(value, "terminal" if name in self.from_terminal else ".env")
        return Setting(default, "default")

    def github_token(self) -> str:
        token = self.get("GITHUB_TOKEN").value
        if token:
            return token
        problem = "" if self.env_file.is_file() else f"The settings file {self.env_file} was not found. "
        raise ConfigError(
            f"{problem}GITHUB_TOKEN is not set. Create a read-only token at "
            "github.com/settings/personal-access-tokens/new and add it to "
            f"{self.env_file} (see .env.example)."
        )


@cache
def load() -> Config:
    """Read the settings file once. A missing file is not an error."""
    env_file = Path(os.environ.get("FIXCOMPASS_ENV_FILE") or ".env")
    from_terminal = frozenset(name for name, value in os.environ.items() if value)
    # An empty terminal variable must not hide the value in the file.
    for name in dotenv_values(env_file):
        if os.environ.get(name) == "":
            del os.environ[name]
    load_dotenv(env_file)
    return Config(env_file=env_file, from_terminal=from_terminal)
