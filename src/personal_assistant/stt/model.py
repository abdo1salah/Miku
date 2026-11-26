import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import whisper

from personal_assistant.config import Settings

# Suppress the PyTorch warning about using CPU when CUDA is available since CPU is intentionally selected
warnings.filterwarnings("ignore", message="Performing inference on CPU when CUDA is available")


class BaseSTT(ABC):
    """Abstract Base Class for Speech-to-Text providers (Open-Closed Principle)."""

    @abstractmethod
    def transcribe(self, audio: Any, **kwargs: Any) -> str:
        """Transcribe an audio file path, audio bytes, or numpy waveform into text."""
        pass


class WhisperSTT(BaseSTT):
    """OpenAI Whisper STT implementation."""

    def __init__(self, model_path_or_name: str | Path, device: str = "cpu"):
        self.device = str(device)
        self.model = whisper.load_model(str(model_path_or_name), device=self.device)

    def transcribe(self, audio: Any, **kwargs: Any) -> str:
        # If raw 16-bit PCM bytes are provided (e.g. from PyAudio mic stream), convert to float32 ndarray
        if isinstance(audio, bytes):
            audio = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0

        # Default fp16 to False on CPU to prevent CPU FP16 fallback warnings
        if "fp16" not in kwargs and self.device == "cpu":
            kwargs["fp16"] = False
        result = self.model.transcribe(audio, **kwargs)
        if isinstance(result, dict):
            return result.get("text", "").strip()
        return str(result).strip()


def _create_whisper_stt(settings: Settings) -> BaseSTT:
    return WhisperSTT(
        model_path_or_name=settings.whisper_model_path,
        device=settings.whisper_device,
    )


# Provider registry: open for extension, closed for modification
_STT_REGISTRY: dict[str, Callable[[Settings], BaseSTT]] = {
    "whisper": _create_whisper_stt,
}


def register_stt_provider(name: str, factory: Callable[[Settings], BaseSTT]) -> None:
    """Register a new STT provider factory without altering existing code."""
    _STT_REGISTRY[name.lower()] = factory


def get_stt_model(settings: Settings | None = None) -> BaseSTT:
    """Factory function to build and return the configured STT model."""
    settings = settings or Settings()
    provider = settings.stt_provider.lower()

    builder = _STT_REGISTRY.get(provider)
    if not builder:
        supported = list(_STT_REGISTRY.keys())
        raise ValueError(f"Unsupported STT provider '{provider}'. Supported: {supported}")

    return builder(settings)