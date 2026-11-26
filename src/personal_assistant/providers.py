"""Provider registry for hosted and local LLM backends.

The setup TUI and the LangChain factories both read from this module so that
adding a new provider is a one-line change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from personal_assistant.config import Settings, get_settings


class ProviderError(RuntimeError):
    """Raised when a provider cannot be reached or is misconfigured."""


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    kind: str  # "openai" | "anthropic" | "ollama"
    base_url: str
    api_key_env: str = ""
    default_model: str = ""
    default_vision_model: str = ""
    models: tuple[str, ...] = field(default_factory=tuple)
    vision_models: tuple[str, ...] = field(default_factory=tuple)
    docs_url: str = ""
    local: bool = False
    requires_key: bool = True
    model_list_path: str = "/models"
    model_list_style: str = "openai"  # "openai" | "anthropic" | "ollama"

    @property
    def api_key_field(self) -> str:
        return f"{self.id.replace('-', '_')}_api_key"


_PROVIDERS: tuple[Provider, ...] = (
    Provider(
        id="nvidia",
        label="NVIDIA NIM",
        kind="openai",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        default_model="nvidia/nemotron-3.5-bolt-e4b",
        default_vision_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        models=(
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "mistralai/mistral-large-4-1t-a52b",
            "moonshotai/kimi-k3.1-pro",
            "minimaxai/minimax-m3.1-flash",
            "google/gemma-3-12b-it",
            "z-ai/glm-5.3-flash",
        ),
        vision_models=(
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "google/gemma-3-12b-it",
            "nvidia/cosmos-reason2-8b",
        ),
        docs_url="https://build.nvidia.com/explore/discover",
    ),
    Provider(
        id="openai",
        label="OpenAI",
        kind="openai",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        default_vision_model="gpt-4o-mini",
        models=(
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1",
            "gpt-4.1-mini",
            "o3-mini",
            "o4-mini",
        ),
        vision_models=("gpt-4o-mini", "gpt-4o", "gpt-4.1", "gpt-4.1-mini"),
        docs_url="https://platform.openai.com/api-keys",
    ),
    Provider(
        id="anthropic",
        label="Anthropic",
        kind="anthropic",
        base_url="https://api.anthropic.com",
        api_key_env="ANTHROPIC_API_KEY",
        default_model="claude-sonnet-4-5",
        default_vision_model="claude-sonnet-4-5",
        models=(
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-3-5-haiku-latest",
            "claude-3-5-sonnet-latest",
        ),
        vision_models=(
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-3-5-sonnet-latest",
        ),
        docs_url="https://console.anthropic.com/settings/keys",
        model_list_path="/v1/models",
        model_list_style="anthropic",
    ),
    Provider(
        id="google",
        label="Google Gemini",
        kind="openai",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GOOGLE_API_KEY",
        default_model="gemini-2.5-flash",
        default_vision_model="gemini-2.5-flash",
        models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
        vision_models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
        docs_url="https://aistudio.google.com/app/apikey",
    ),
    Provider(
        id="groq",
        label="Groq",
        kind="openai",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
        default_vision_model="meta-llama/llama-4-scout-17b-16e-instruct",
        models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
        ),
        vision_models=("meta-llama/llama-4-scout-17b-16e-instruct",),
        docs_url="https://console.groq.com/keys",
    ),
    Provider(
        id="openrouter",
        label="OpenRouter",
        kind="openai",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="openrouter/auto",
        default_vision_model="openrouter/auto",
        models=("openrouter/auto",),
        vision_models=("openrouter/auto",),
        docs_url="https://openrouter.ai/keys",
    ),
    Provider(
        id="deepseek",
        label="DeepSeek",
        kind="openai",
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
        default_vision_model="deepseek-chat",
        models=("deepseek-chat", "deepseek-reasoner"),
        vision_models=("deepseek-chat",),
        docs_url="https://platform.deepseek.com/api_keys",
    ),
    Provider(
        id="mistral",
        label="Mistral AI",
        kind="openai",
        base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
        default_model="mistral-large-latest",
        default_vision_model="pixtral-large-latest",
        models=("mistral-large-latest", "mistral-small-latest", "pixtral-large-latest"),
        vision_models=("pixtral-large-latest", "pixtral-12b-2409"),
        docs_url="https://console.mistral.ai/api-keys",
    ),
    Provider(
        id="xai",
        label="xAI Grok",
        kind="openai",
        base_url="https://api.x.ai/v1",
        api_key_env="XAI_API_KEY",
        default_model="grok-2-latest",
        default_vision_model="grok-2-vision-latest",
        models=("grok-2-latest", "grok-2-vision-latest", "grok-beta"),
        vision_models=("grok-2-vision-latest",),
        docs_url="https://console.x.ai/",
    ),
    Provider(
        id="together",
        label="Together AI",
        kind="openai",
        base_url="https://api.together.xyz/v1",
        api_key_env="TOGETHER_API_KEY",
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        default_vision_model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        models=(
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "meta-llama/Llama-4-Scout-17B-16E-Instruct",
            "Qwen/Qwen2.5-72B-Instruct-Turbo",
        ),
        vision_models=("meta-llama/Llama-4-Scout-17B-16E-Instruct",),
        docs_url="https://api.together.xyz/settings/api-keys",
    ),
    Provider(
        id="fireworks",
        label="Fireworks AI",
        kind="openai",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_env="FIREWORKS_API_KEY",
        default_model="accounts/fireworks/models/llama-v3p3-70b-instruct",
        default_vision_model="accounts/fireworks/models/llama-v3p2-11b-vision-instruct",
        models=(
            "accounts/fireworks/models/llama-v3p3-70b-instruct",
            "accounts/fireworks/models/llama-v3p2-11b-vision-instruct",
        ),
        vision_models=("accounts/fireworks/models/llama-v3p2-11b-vision-instruct",),
        docs_url="https://fireworks.ai/account/api-keys",
    ),
    Provider(
        id="ollama",
        label="Ollama (local)",
        kind="ollama",
        base_url="http://localhost:11434",
        default_model="qwen3:4b-instruct-32k",
        default_vision_model="glm-ocr:latest",
        models=(
            "qwen3:4b-instruct-32k",
            "qwen3.5:4b",
            "lfm2.5:8b",
            "llama3.2:3b",
        ),
        vision_models=("glm-ocr:latest", "llava:latest", "llama3.2-vision:latest"),
        docs_url="https://ollama.com/library",
        local=True,
        requires_key=False,
        model_list_path="/api/tags",
        model_list_style="ollama",
    ),
    Provider(
        id="lmstudio",
        label="LM Studio (local)",
        kind="openai",
        base_url="http://localhost:1234/v1",
        default_model="",
        default_vision_model="",
        docs_url="https://lmstudio.ai/docs/app/api",
        local=True,
        requires_key=False,
    ),
    Provider(
        id="custom",
        label="Custom OpenAI-compatible",
        kind="openai",
        base_url="",
        api_key_env="CUSTOM_API_KEY",
        default_model="",
        default_vision_model="",
        docs_url="",
        requires_key=False,
    ),
)

PROVIDERS: dict[str, Provider] = {provider.id: provider for provider in _PROVIDERS}
PROVIDER_IDS: tuple[str, ...] = tuple(PROVIDERS)


def get_provider(provider_id: str) -> Provider:
    key = (provider_id or "").strip().lower()
    provider = PROVIDERS.get(key)
    if provider is None:
        supported = ", ".join(PROVIDER_IDS)
        raise ProviderError(f"Unknown provider '{provider_id}'. Supported: {supported}")
    return provider


def resolve_api_key(provider: Provider, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    value = getattr(settings, provider.api_key_field, "") or ""
    if not value and provider.api_key_env:
        value = os.getenv(provider.api_key_env, "")
    return value.strip()


def resolve_base_url(
    provider: Provider,
    settings: Settings | None = None,
    *,
    for_ocr: bool = False,
) -> str:
    settings = settings or get_settings()
    if for_ocr and getattr(settings, "ocr_base_url", ""):
        return settings.ocr_base_url.rstrip("/")
    if not for_ocr and getattr(settings, "llm_base_url", ""):
        return settings.llm_base_url.rstrip("/")
    return provider.base_url.rstrip("/")


def resolve_model(
    provider: Provider,
    settings: Settings | None = None,
    *,
    for_ocr: bool = False,
) -> str:
    settings = settings or get_settings()
    if for_ocr:
        configured = getattr(settings, "ocr_model", "") or ""
        if configured:
            return configured
        if provider.kind == "ollama":
            configured = getattr(settings, "ollama_ocr_model", "") or ""
            if configured:
                return configured
        return provider.default_vision_model or provider.default_model
    configured = getattr(settings, "llm_model", "") or ""
    if configured:
        return configured
    if provider.kind == "ollama":
        configured = getattr(settings, "ollama_model", "") or ""
        if configured:
            return configured
    return provider.default_model


def _headers(provider: Provider, api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if provider.model_list_style == "anthropic":
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _parse_models(provider: Provider, data: Any) -> list[str]:
    raw_items: list[Any]
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = data.get("data") or data.get("models") or []
    else:
        raw_items = []

    models: set[str] = set()
    for item in raw_items:
        if isinstance(item, dict):
            name = item.get("id") or item.get("name") or item.get("model")
        else:
            name = str(item)
        if name:
            models.add(str(name))
    return sorted(models, key=str.lower)


def fetch_models(
    provider: Provider,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 20.0,
) -> list[str]:
    """Fetch the live model list for a provider.

    Raises ProviderError with a human-readable message on failure.
    """
    base = (base_url or provider.base_url).rstrip("/")
    if not base:
        raise ProviderError("No base URL configured for this provider.")
    if provider.requires_key and not api_key:
        raise ProviderError(
            f"{provider.label} needs an API key. "
            f"Set {provider.api_key_env} or run the setup wizard again."
        )

    url = f"{base}{provider.model_list_path}"
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
            response = client.get(url, headers=_headers(provider, api_key or ""))
    except httpx.RequestError as exc:
        raise ProviderError(f"Could not reach {provider.label} at {base}: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text[:300].replace("\n", " ")
        raise ProviderError(
            f"{provider.label} returned HTTP {response.status_code}: {detail}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(f"{provider.label} returned an invalid model list.") from exc

    models = _parse_models(provider, data)
    if not models:
        raise ProviderError(f"{provider.label} returned an empty model list.")
    return models


def test_connection(
    provider: Provider,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[bool, str]:
    try:
        models = fetch_models(provider, base_url=base_url, api_key=api_key)
    except ProviderError as exc:
        return False, str(exc)
    return True, f"Connected. {len(models)} model(s) available."
