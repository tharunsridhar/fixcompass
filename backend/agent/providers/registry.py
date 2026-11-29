"""The known model providers, and how one is chosen from the settings."""

from dataclasses import dataclass, field

import config

from agent.providers.anthropic_provider import AnthropicProvider
from agent.providers.base import Provider
from agent.providers.fake import FakeProvider
from agent.providers.json_mode import JsonMode
from agent.providers.openai_compatible import OpenAICompatible

DEFAULT_PROVIDER = "groq"
TOOL_MODES = ("native", "json")


@dataclass(frozen=True)
class Info:
    name: str
    adapter: str  # "openai_compatible", "anthropic" or "fake"
    base_url: str = ""
    key_var: str = ""
    default_model: str = ""
    temperature: float | None = 0.0  # None means: do not send it
    local: bool = False
    key_optional: bool = False

    @property
    def takes_address(self) -> bool:
        """Only local and custom providers use LLM_BASE_URL, so a cloud key is never sent elsewhere."""
        return self.local or self.name == "custom"


def _cloud(name: str, url: str, key: str, model: str = "", temperature: float | None = 0.0) -> Info:
    return Info(name, "openai_compatible", url, key, model, temperature)


def _local(name: str, port: int) -> Info:
    return Info(name, "openai_compatible", f"http://localhost:{port}/v1", local=True)


PROVIDERS = {
    info.name: info
    for info in (
        _cloud("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "qwen/qwen3.8-27b"),
        Info("anthropic", "anthropic", "", "ANTHROPIC_API_KEY", "claude-opus-5-5", None),
        _cloud("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", temperature=None),
        _cloud("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
        _cloud("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        _cloud("xai", "https://api.x.ai/v1", "XAI_API_KEY"),
        _local("ollama", 11434),
        _local("lmstudio", 1234),
        _local("llamacpp", 8080),
        _local("vllm", 8000),
        Info("custom", "openai_compatible", key_var="LLM_API_KEY", key_optional=True),
        Info("fake", "fake", default_model="fake-model", temperature=None),
    )
}


@dataclass(frozen=True)
class Selection:
    info: Info
    model: str
    base_url: str
    tool_mode: str
    key: str = field(default="", repr=False)

    def identity(self) -> dict[str, object]:
        """What makes one model's answers different from another's. Never holds the key."""
        return {
            "provider": self.info.name,
            "base_url": self.base_url,
            "model": self.model,
            "tool_mode": self.tool_mode,
            "temperature": self.info.temperature,
        }


def get_info(name: str) -> Info:
    if name not in PROVIDERS:
        raise config.ConfigError(f"Unknown provider {name!r}. Valid names: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]


def select(
    settings: config.Config,
    provider: str | None = None,
    model: str | None = None,
    *,
    need_model: bool = True,
) -> Selection:
    """Command option first, then the terminal, then the settings file, then the default."""
    configured = settings.get("LLM_PROVIDER", default=DEFAULT_PROVIDER).value
    info = get_info(provider or configured)
    # LLM_MODEL belongs to the configured provider. Another provider chosen on the command line
    # must not be sent that model name.
    wanted = settings.get("LLM_MODEL", model).value if model or info.name == configured else ""
    chosen = wanted or info.default_model
    if need_model and not chosen:
        raise config.ConfigError(f"No model chosen for {info.name}. Set LLM_MODEL or use --model.")

    base_url = info.base_url
    if info.takes_address:
        base_url = settings.get("LLM_BASE_URL", default=info.base_url).value
        if not base_url:
            raise config.ConfigError("The custom provider needs LLM_BASE_URL.")

    key = settings.get(info.key_var).value if info.key_var else ""
    if info.key_var and not key and not info.key_optional:
        raise config.ConfigError(
            f"{info.key_var} is not set, and {info.name} needs it. Add it to {settings.env_file} "
            "or run: python -m cli setup"
        )

    tool_mode = settings.get("LLM_TOOL_MODE", default="native").value
    if tool_mode not in TOOL_MODES:
        raise config.ConfigError(f"LLM_TOOL_MODE must be one of: {', '.join(TOOL_MODES)}")
    return Selection(info, chosen, base_url, tool_mode, key)


def create(selection: Selection) -> Provider:
    info = selection.info
    provider: Provider
    if info.adapter == "anthropic":
        provider = AnthropicProvider(selection.model, selection.key)
    elif info.adapter == "fake":
        provider = FakeProvider(models=[selection.model])
    else:
        # The OpenAI client needs some key value, even for a server that ignores it.
        key = selection.key or "local"
        provider = OpenAICompatible(selection.model, selection.base_url, key, info.temperature)
    return JsonMode(provider) if selection.tool_mode == "json" else provider


def key_status(settings: config.Config) -> list[tuple[str, str]]:
    status = []
    for info in PROVIDERS.values():
        if not info.key_var:
            status.append((info.name, "no key needed"))
        elif settings.get(info.key_var).value:
            status.append((info.name, "key set"))
        else:
            status.append((info.name, "no key"))
    return status
