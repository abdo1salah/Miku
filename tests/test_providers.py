"""Unit tests for provider metadata and local config persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from personal_assistant import config
from personal_assistant.config import Settings, load_secrets, load_user_config
from personal_assistant.providers import (
    PROVIDERS,
    ProviderError,
    get_provider,
    resolve_api_key,
    resolve_base_url,
    resolve_model,
)
from personal_assistant.providers import (
    test_connection as check_connection,
)


def test_provider_ids_are_unique_and_complete() -> None:
    assert len(PROVIDERS) == len(set(PROVIDERS))
    for provider in PROVIDERS.values():
        assert provider.id
        assert provider.label
        assert provider.kind in {"openai", "anthropic", "ollama"}
        if provider.id != "custom" and not provider.local:
            assert provider.base_url
        if provider.requires_key:
            assert provider.api_key_env


def test_known_providers_are_registered() -> None:
    for provider_id in ("nvidia", "openai", "anthropic", "google", "groq", "ollama"):
        assert get_provider(provider_id).id == provider_id


def test_unknown_provider_raises() -> None:
    with pytest.raises(ProviderError):
        get_provider("does-not-exist")


def test_resolution_prefers_configured_values() -> None:
    provider = get_provider("nvidia")
    settings = Settings(
        model_provider="nvidia",
        llm_model="custom/model",
        llm_base_url="https://example.test/v1",
        nvidia_api_key="secret-key",
        ocr_model="vision/model",
        ocr_base_url="https://vision.test/v1",
    )

    assert resolve_model(provider, settings) == "custom/model"
    assert resolve_base_url(provider, settings) == "https://example.test/v1"
    assert resolve_api_key(provider, settings) == "secret-key"
    assert resolve_model(provider, settings, for_ocr=True) == "vision/model"
    assert resolve_base_url(provider, settings, for_ocr=True) == "https://vision.test/v1"


def test_resolution_falls_back_to_provider_defaults() -> None:
    provider = get_provider("nvidia")
    settings = Settings(model_provider="nvidia", nvidia_api_key="")

    assert resolve_model(provider, settings) == provider.default_model
    assert resolve_base_url(provider, settings) == provider.base_url


def test_ollama_ocr_fallback() -> None:
    provider = get_provider("ollama")
    settings = Settings(
        model_provider="ollama",
        ollama_ocr_model="glm-ocr:latest",
    )

    assert resolve_model(provider, settings, for_ocr=True) == "glm-ocr:latest"


def test_custom_provider_without_base_url_fails_cleanly() -> None:
    provider = get_provider("custom")
    ok, message = check_connection(provider, base_url="", api_key="")
    assert not ok
    assert "base URL" in message


def test_save_and_load_config(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_PATH", config_path)

    config.save_user_config({"provider": "nvidia", "model": "model-a"})
    config.save_user_config({"ocr_model": "vision-a"})

    loaded = load_user_config()
    assert loaded == {
        "provider": "nvidia",
        "model": "model-a",
        "ocr_model": "vision-a",
    }
    assert json.loads(config_path.read_text(encoding="utf-8"))["provider"] == "nvidia"


def test_save_secret_is_private(tmp_path: Path, monkeypatch) -> None:
    secrets_path = tmp_path / "secrets.env"
    monkeypatch.setattr(config, "SECRETS_PATH", secrets_path)

    config.save_secret("NVIDIA_API_KEY", "abc123")

    assert load_secrets()["NVIDIA_API_KEY"] == "abc123"
    assert oct(secrets_path.stat().st_mode & 0o777) == oct(0o600)

    config.save_secret("NVIDIA_API_KEY", "")
    assert "NVIDIA_API_KEY" not in load_secrets()


def test_secret_values_are_not_exposed_in_repr() -> None:
    settings = Settings(nvidia_api_key="super-secret")
    assert "super-secret" not in repr(settings)


def test_model_factories_cover_every_provider() -> None:
    from personal_assistant.agent.llm import get_chat_model, get_ocr_model

    for provider in PROVIDERS.values():
        updates = {
            "model_provider": provider.id,
            "llm_model": provider.default_model or "test-model",
            "ocr_provider": provider.id,
            "ocr_model": provider.default_vision_model or provider.default_model or "test-model",
        }
        if provider.requires_key:
            updates[provider.api_key_field] = "test-key"
        if provider.id == "custom":
            updates["llm_base_url"] = "https://example.test/v1"
            updates["ocr_base_url"] = "https://example.test/v1"
        settings = Settings(**updates)

        assert get_chat_model(settings) is not None
        assert get_ocr_model(settings) is not None
