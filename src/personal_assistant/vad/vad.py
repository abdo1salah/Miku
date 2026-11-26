from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from silero_vad import VADIterator, get_speech_timestamps, load_silero_vad

from personal_assistant.config import Settings


class BaseVAD(ABC):
    """Abstract Base Class for Voice Activity Detection providers."""

    @abstractmethod
    def get_speech_probability(self, chunk: torch.Tensor | np.ndarray | bytes) -> float:
        """Calculate speech probability for a single audio chunk (e.g., 512 samples at 16kHz)."""
        pass

    @abstractmethod
    def is_speech(
        self, chunk: torch.Tensor | np.ndarray | bytes, threshold: float | None = None
    ) -> bool:
        """Check whether the given chunk contains speech exceeding the threshold."""
        pass

    @abstractmethod
    def get_speech_timestamps(
        self, audio: torch.Tensor | np.ndarray | str | Path, **kwargs: Any
    ) -> list[dict[str, int]]:
        """Extract start and end sample timestamps of speech segments from audio."""
        pass

    @abstractmethod
    def create_iterator(
        self, threshold: float | None = None, **kwargs: Any
    ) -> VADIterator:
        """Create a streaming VADIterator for frame-by-frame microphone capture."""
        pass


class SileroVAD(BaseVAD):
    """Silero VAD implementation."""

    def __init__(
        self,
        onnx: bool = True,
        sampling_rate: int = 16000,
        threshold: float = 0.5,
    ):
        self.sampling_rate = sampling_rate
        self.threshold = threshold
        self.model = load_silero_vad(onnx=onnx)

    def _to_tensor(self, audio: torch.Tensor | np.ndarray | bytes | str | Path) -> torch.Tensor:
        """Helper to convert audio inputs (file path, raw bytes, ndarray) into a 1D float32 Tensor."""
        if isinstance(audio, (str, Path)):
            from whisper.audio import load_audio
            return torch.from_numpy(load_audio(str(audio)))

        if isinstance(audio, bytes):
            # Assumes 16-bit PCM (e.g. from standard PyAudio microphone stream)
            data = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
            return torch.from_numpy(data)

        if isinstance(audio, np.ndarray):
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            return torch.from_numpy(audio)

        if isinstance(audio, torch.Tensor):
            return audio.float()

        raise TypeError(f"Unsupported audio type: {type(audio)}")

    def get_speech_probability(self, chunk: torch.Tensor | np.ndarray | bytes) -> float:
        tensor = self._to_tensor(chunk)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        n_samples = tensor.shape[-1]
        # Silero VAD operates on 512 samples at 16kHz
        if n_samples == 512:
            return float(self.model(tensor, self.sampling_rate).item())
        elif n_samples > 512:
            probs = [
                self.model(tensor[:, i : i + 512], self.sampling_rate).item()
                for i in range(0, n_samples - 512 + 1, 512)
            ]
            return float(max(probs)) if probs else 0.0
        else:
            padded = torch.nn.functional.pad(tensor, (0, 512 - n_samples))
            return float(self.model(padded, self.sampling_rate).item())

    def is_speech(
        self, chunk: torch.Tensor | np.ndarray | bytes, threshold: float | None = None
    ) -> bool:
        th = self.threshold if threshold is None else threshold
        return self.get_speech_probability(chunk) >= th

    def get_speech_timestamps(
        self, audio: torch.Tensor | np.ndarray | str | Path, **kwargs: Any
    ) -> list[dict[str, int]]:
        tensor = self._to_tensor(audio)
        th = kwargs.pop("threshold", self.threshold)
        sr = kwargs.pop("sampling_rate", self.sampling_rate)
        return get_speech_timestamps(
            tensor,
            self.model,
            threshold=th,
            sampling_rate=sr,
            **kwargs,
        )

    def create_iterator(
        self, threshold: float | None = None, **kwargs: Any
    ) -> VADIterator:
        th = self.threshold if threshold is None else threshold
        sr = kwargs.pop("sampling_rate", self.sampling_rate)
        return VADIterator(
            self.model,
            threshold=th,
            sampling_rate=sr,
            **kwargs,
        )


def _create_silero_vad(settings: Settings) -> BaseVAD:
    return SileroVAD(
        onnx=settings.vad_use_onnx,
        sampling_rate=settings.vad_sampling_rate,
        threshold=settings.vad_threshold,
    )


# Provider registry: open for extension, closed for modification
_VAD_REGISTRY: dict[str, Callable[[Settings], BaseVAD]] = {
    "silero": _create_silero_vad,
}


def register_vad_provider(name: str, factory: Callable[[Settings], BaseVAD]) -> None:
    """Register a new VAD provider factory without modifying existing code."""
    _VAD_REGISTRY[name.lower()] = factory


def get_vad_model(settings: Settings | None = None) -> BaseVAD:
    """Factory function to build and return the configured VAD model."""
    settings = settings or Settings()
    provider = settings.vad_provider.lower()

    builder = _VAD_REGISTRY.get(provider)
    if not builder:
        supported = list(_VAD_REGISTRY.keys())
        raise ValueError(f"Unsupported VAD provider '{provider}'. Supported: {supported}")

    return builder(settings)
