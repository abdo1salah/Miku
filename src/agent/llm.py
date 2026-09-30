from typing import Callable
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from personal_assistant.config import Settings
from agent.prompts import SYSTEM_PROMPT



def _create_ollama_model(settings: Settings) -> BaseChatModel:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
    )


# Registry mapping provider names to their factory builders
_PROVIDER_REGISTRY: dict[str, Callable[[Settings], BaseChatModel]] = {
    "ollama": _create_ollama_model,
    # Future additions:
    # "openai": _create_openai_model,
    # "anthropic": _create_anthropic_model,
}


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Returns a provider-agnostic LangChain BaseChatModel."""
    settings = settings or Settings()
    provider = getattr(settings, "model_provider", "ollama").lower()

    builder = _PROVIDER_REGISTRY.get(provider)
    if not builder:
        supported = list(_PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unsupported provider '{provider}'. Supported: {supported}")

    return builder(settings)


def get_ocr_model(settings: Settings | None = None) -> BaseChatModel:
    """Returns a vision/OCR model configured for document OCR."""
    settings = settings or Settings()
    return ChatOllama(
        model=settings.ollama_ocr_model,
        base_url=settings.ollama_base_url,
    )
