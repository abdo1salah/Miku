"""Application settings and persistent user configuration.

Secrets are kept out of the repository:

* non-secret settings live in ``~/.config/miku/config.json``
* API keys live in ``~/.config/miku/secrets.env`` (chmod 600)

Both locations can be overridden with ``MIKU_CONFIG_DIR``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = PACKAGE_DIR.parent.parent
PROJECT_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").is_file() else Path.cwd()
ASSETS_DIR = PACKAGE_DIR / "assets"
LEGACY_DATA_DIR = PROJECT_ROOT / "data"
LEGACY_MODELS_DIR = PROJECT_ROOT / "models"


def user_config_dir() -> Path:
    override = os.getenv("MIKU_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.getenv("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "miku"


def user_data_dir() -> Path:
    override = os.getenv("MIKU_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "miku"


USER_CONFIG_DIR = user_config_dir()
CONFIG_PATH = USER_CONFIG_DIR / "config.json"
SECRETS_PATH = USER_CONFIG_DIR / "secrets.env"

USER_DATA_DIR = user_data_dir()
MODEL_DIR = USER_DATA_DIR / "models"
CHECKPOINT_DB_PATH = USER_DATA_DIR / "checkpoints.db"
MEMORY_DB_PATH = USER_DATA_DIR / "memory.db"


def _backup_sqlite(source: Path, destination: Path) -> None:
    import sqlite3

    destination.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(source))
    dst = sqlite3.connect(str(destination))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def migrate_legacy_data() -> None:
    """Copy legacy in-repo databases into the per-user data directory once."""
    if os.getenv("MIKU_SKIP_LEGACY_MIGRATION", "").strip():
        return
    if not LEGACY_DATA_DIR.exists():
        return
    USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, destination in (
        ("memory.db", MEMORY_DB_PATH),
        ("checkpoints.db", CHECKPOINT_DB_PATH),
    ):
        source = LEGACY_DATA_DIR / name
        if source.is_file() and not destination.exists():
            try:
                _backup_sqlite(source, destination)
            except Exception:
                pass


def _first_existing_model(filename: str) -> Path:
    for base in (MODEL_DIR, LEGACY_MODELS_DIR):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return MODEL_DIR / filename


def default_wakeword_model_path() -> Path:
    packaged = ASSETS_DIR / "models" / "miku.onnx"
    if packaged.is_file():
        return packaged
    return _first_existing_model("miku.onnx")

_CONFIG_TO_FIELD = {
    "provider": "model_provider",
    "model": "llm_model",
    "base_url": "llm_base_url",
    "ocr_provider": "ocr_provider",
    "ocr_model": "ocr_model",
    "ocr_base_url": "ocr_base_url",
}


def load_user_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _atomic_write(path: Path, content: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def save_user_config(config: dict[str, Any]) -> Path:
    existing = load_user_config()
    existing.update(config)
    _atomic_write(CONFIG_PATH, json.dumps(existing, indent=2, sort_keys=True) + "\n")
    return CONFIG_PATH


def load_secrets() -> dict[str, str]:
    secrets: dict[str, str] = {}
    if not SECRETS_PATH.exists():
        return secrets
    try:
        lines = SECRETS_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return secrets
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        secrets[key.strip()] = value.strip().strip('"').strip("'")
    return secrets


def save_secret(name: str, value: str) -> Path:
    secrets = load_secrets()
    if value:
        secrets[name] = value
    else:
        secrets.pop(name, None)
    lines = [
        "# Miku assistant secrets. Keep this file private (chmod 600).",
        "# Generated by `personal-assistant setup`.",
    ]
    for key in sorted(secrets):
        lines.append(f"{key}={secrets[key]}")
    _atomic_write(SECRETS_PATH, "\n".join(lines) + "\n", mode=0o600)
    return SECRETS_PATH


class JsonConfigSource(PydanticBaseSettingsSource):
    """Pydantic settings source that reads the user's config.json."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        config = load_user_config()
        mapped: dict[str, Any] = {}
        for key, value in config.items():
            mapped[_CONFIG_TO_FIELD.get(key, key)] = value
        return mapped


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(SECRETS_PATH)),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Settings
    model_provider: str = Field(default="ollama")
    llm_model: str = Field(default="")
    llm_base_url: str = Field(default="")
    ollama_model: str = Field(default="qwen3:4b-instruct-32k")
    ollama_ocr_model: str = Field(default="glm-ocr:latest")
    ollama_base_url: str = Field(default="http://localhost:11434")

    # OCR / vision Settings
    ocr_provider: str = Field(default="")
    ocr_model: str = Field(default="")
    ocr_base_url: str = Field(default="")

    # Provider API keys (loaded from secrets.env or the environment)
    nvidia_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    anthropic_api_key: str = Field(default="", repr=False)
    google_api_key: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)
    openrouter_api_key: str = Field(default="", repr=False)
    deepseek_api_key: str = Field(default="", repr=False)
    mistral_api_key: str = Field(default="", repr=False)
    xai_api_key: str = Field(default="", repr=False)
    together_api_key: str = Field(default="", repr=False)
    fireworks_api_key: str = Field(default="", repr=False)
    custom_api_key: str = Field(default="", repr=False)

    # STT Settings
    stt_provider: str = Field(default="whisper")
    whisper_model_path: Path = Field(
        default_factory=lambda: _first_existing_model("base.en.pt")
    )
    whisper_model_size: str = Field(default="distil-large-v3")
    whisper_device: str = Field(default="cpu")

    # TTS Settings
    tts_provider: str = Field(default="piper")
    piper_model_path: Path = Field(
        default_factory=lambda: _first_existing_model("en_US-lessac-medium.onnx")
    )

    # VAD Settings
    vad_provider: str = Field(default="silero")
    vad_threshold: float = Field(default=0.5)
    vad_sampling_rate: int = Field(default=16000)
    vad_use_onnx: bool = Field(default=True)
    barge_in_threshold: float = Field(default=0.7)

    # Wake Word Settings
    wakeword_provider: str = Field(default="livekit")

    # Conversation timing
    followup_initial_seconds: float = Field(default=6.0)
    followup_awaiting_reply_seconds: float = Field(default=8.0)
    followup_default_seconds: float = Field(default=4.0)
    wakeword_model_path: Path = Field(default_factory=default_wakeword_model_path)
    wakeword_threshold: float = Field(default=0.15)
    wakeword_chunk_size: int = Field(default=1280)
    wakeword_debounce: float = Field(default=2.0)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            JsonConfigSource(settings_cls),
            file_secret_settings,
        )


def get_settings() -> Settings:
    """Build settings from env vars, .env files, and the user config."""
    return Settings()
