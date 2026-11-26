"""LangChain model factories for hosted and local providers."""

from __future__ import annotations

from collections.abc import Callable

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from personal_assistant.config import Settings, get_settings
from personal_assistant.providers import (
    Provider,
    ProviderError,
    get_provider,
    resolve_api_key,
    resolve_base_url,
    resolve_model,
)


def _placeholder_key(provider: Provider) -> str:
    if provider.local or provider.id == "custom":
        return "not-needed"
    return ""


def _build_model(
    provider: Provider,
    *,
    model: str,
    base_url: str,
    api_key: str,
) -> BaseChatModel:
    if not model:
        raise ProviderError(
            f"No model configured for {provider.label}. "
            "Run `personal-assistant setup` or set a model in config.json."
        )

    if provider.kind == "ollama":
        return ChatOllama(model=model, base_url=base_url)

    if provider.kind == "anthropic":
        if not api_key:
            raise ProviderError(
                f"{provider.label} needs an API key. "
                "Run `personal-assistant setup` to configure it."
            )
        return ChatAnthropic(
            model=model,
            api_key=api_key,
            base_url=base_url or None,
            timeout=120,
            max_retries=2,
        )

    if provider.requires_key and not api_key:
        raise ProviderError(
            f"{provider.label} needs an API key. "
            "Run `personal-assistant setup` to configure it."
        )

    return ChatOpenAI(
        model=model,
        api_key=api_key or _placeholder_key(provider),
        base_url=base_url or None,
        timeout=120,
        max_retries=2,
    )


def _create_model(settings: Settings, *, for_ocr: bool = False) -> BaseChatModel:
    if for_ocr:
        provider_id = getattr(settings, "ocr_provider", "") or settings.model_provider
    else:
        provider_id = settings.model_provider
    provider = get_provider(provider_id)
    return _build_model(
        provider,
        model=resolve_model(provider, settings, for_ocr=for_ocr),
        base_url=resolve_base_url(provider, settings, for_ocr=for_ocr),
        api_key=resolve_api_key(provider, settings),
    )


def _create_ollama_model(settings: Settings) -> BaseChatModel:
    return _build_model(
        get_provider("ollama"),
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        api_key="",
    )


# Registry kept for backwards compatibility with the original design.
_PROVIDER_REGISTRY: dict[str, Callable[[Settings], BaseChatModel]] = {
    "ollama": _create_ollama_model,
}


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Return a provider-agnostic LangChain BaseChatModel for chat."""
    settings = settings or get_settings()
    provider = (getattr(settings, "model_provider", "ollama") or "ollama").lower()
    if provider in _PROVIDER_REGISTRY and not getattr(settings, "llm_model", ""):
        return _PROVIDER_REGISTRY[provider](settings)
    return _create_model(settings)


def get_ocr_model(settings: Settings | None = None) -> BaseChatModel:
    """Return a vision model configured for document/image OCR."""
    settings = settings or get_settings()
    return _create_model(settings, for_ocr=True)
