import io
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from piper import PiperVoice

from personal_assistant.config import Settings


class BaseTTS(ABC):
    """Abstract Base Class for Text-to-Speech providers (Open-Closed Principle)."""

    @abstractmethod
    def synthesize_to_file(self, text: str, output_path: str | Path, **kwargs: Any) -> Path:
        """Synthesize text into a WAV file."""
        pass

    @abstractmethod
    def synthesize_to_bytes(self, text: str, **kwargs: Any) -> bytes:
        """Synthesize text and return WAV audio bytes in memory."""
        pass


class PiperTTS(BaseTTS):
    """Piper TTS implementation."""

    def __init__(self, model_path_or_name: str | Path):
        self.model_path = Path(model_path_or_name)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Piper model not found at {self.model_path}")
        self.voice = PiperVoice.load(str(self.model_path))

    def synthesize_to_file(self, text: str, output_path: str | Path, **kwargs: Any) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file, **kwargs)
        return path

    def synthesize_to_bytes(self, text: str, **kwargs: Any) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file, **kwargs)
        return buffer.getvalue()


def _create_piper_tts(settings: Settings) -> BaseTTS:
    return PiperTTS(model_path_or_name=settings.piper_model_path)


# Provider registry: open for extension, closed for modification
_TTS_REGISTRY: dict[str, Callable[[Settings], BaseTTS]] = {
    "piper": _create_piper_tts,
}


def register_tts_provider(name: str, factory: Callable[[Settings], BaseTTS]) -> None:
    """Register a new TTS provider factory without altering existing code."""
    _TTS_REGISTRY[name.lower()] = factory


def get_tts_model(settings: Settings | None = None) -> BaseTTS:
    """Factory function to build and return the configured TTS model."""
    settings = settings or Settings()
    provider = settings.tts_provider.lower()

    builder = _TTS_REGISTRY.get(provider)
    if not builder:
        supported = list(_TTS_REGISTRY.keys())
        raise ValueError(f"Unsupported TTS provider '{provider}'. Supported: {supported}")

    return builder(settings)