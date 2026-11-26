import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from livekit.wakeword import WakeWordModel

from personal_assistant.config import Settings


@dataclass
class WakeWordResult:
    """Represents a wake word prediction outcome."""
    score: float
    detected: bool


class BaseWakeWord(ABC):
    """Abstract Base Class for Wake Word detection providers (Open-Closed Principle)."""

    @property
    @abstractmethod
    def chunk_size(self) -> int:
        """The required number of audio samples per frame (e.g. 1280 samples = 80ms at 16kHz)."""
        pass

    @property
    @abstractmethod
    def threshold(self) -> float:
        """The detection score threshold."""
        pass

    @abstractmethod
    def predict(
        self, chunk: bytes | np.ndarray, threshold: float | None = None
    ) -> WakeWordResult:
        """Predict wake word probability on a streaming audio frame."""
        pass

    @abstractmethod
    def predict_clip(
        self, audio: str | Path | np.ndarray, threshold: float | None = None
    ) -> list[WakeWordResult]:
        """Run prediction across an entire audio clip or file."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal sliding window buffers and detection state."""
        pass


class LiveKitWakeWord(BaseWakeWord):
    """LiveKit Conv-Attention Wake Word implementation."""

    def __init__(
        self,
        model_path: str | Path,
        threshold: float = 0.15,
        chunk_size: int = 1280,
        debounce: float = 2.0,
        buffer_frames: int = 25,  # 25 frames * 1280 = 32,000 samples (2.0s window)
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Wake word model not found at {self.model_path}")

        self._threshold = threshold
        self._chunk_size = chunk_size
        self._debounce = debounce
        self._buffer_frames = buffer_frames

        # Load LiveKit model
        self.model = WakeWordModel(models=[str(self.model_path)])
        self.model_name = self.model_path.stem

        # Rolling audio window for streaming inference
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=self._buffer_frames)
        self._last_detection_time = 0.0

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, val: float) -> None:
        self._threshold = val

    def _prepare_chunk(self, chunk: bytes | np.ndarray) -> np.ndarray:
        if isinstance(chunk, bytes):
            return np.frombuffer(chunk, dtype=np.int16)
        if isinstance(chunk, np.ndarray):
            if chunk.dtype != np.int16:
                if np.issubdtype(chunk.dtype, np.floating):
                    return (chunk * 32767).astype(np.int16)
                return chunk.astype(np.int16)
            return chunk
        raise TypeError(f"Unsupported audio chunk type: {type(chunk)}")

    def predict(
        self, chunk: bytes | np.ndarray, threshold: float | None = None
    ) -> WakeWordResult:
        th = self._threshold if threshold is None else threshold
        audio_array = self._prepare_chunk(chunk)
        self._frame_buffer.append(audio_array)

        # Wait until we have enough audio for the 2-second classifier window
        if len(self._frame_buffer) < self._buffer_frames:
            return WakeWordResult(score=0.0, detected=False)

        full_window = np.concatenate(list(self._frame_buffer))
        scores = self.model.predict(full_window)
        score = float(scores.get(self.model_name, max(scores.values()) if scores else 0.0))

        now = time.monotonic()
        detected = False
        if score >= th and (now - self._last_detection_time >= self._debounce):
            self._last_detection_time = now
            detected = True
            # Clear frame buffer to prevent immediate duplicate triggers
            self._frame_buffer.clear()

        return WakeWordResult(score=score, detected=detected)

    def predict_clip(
        self, audio: str | Path | np.ndarray, threshold: float | None = None
    ) -> list[WakeWordResult]:
        th = self._threshold if threshold is None else threshold
        if isinstance(audio, (str, Path)):
            from whisper.audio import load_audio
            # load_audio resamples any audio format directly to 16kHz mono float32
            audio = (load_audio(str(audio)) * 32767).astype(np.int16)
        elif isinstance(audio, np.ndarray) and np.issubdtype(audio.dtype, np.floating):
            audio = (audio * 32767).astype(np.int16)

        window_size = self._buffer_frames * self._chunk_size
        results: list[WakeWordResult] = []

        if len(audio) < window_size:
            # Pad short clips to window size
            padded = np.pad(audio, (0, window_size - len(audio)))
            scores = self.model.predict(padded)
            score = float(scores.get(self.model_name, max(scores.values()) if scores else 0.0))
            return [WakeWordResult(score=score, detected=bool(score >= th))]

        for start in range(0, len(audio) - window_size + 1, self._chunk_size):
            window = audio[start : start + window_size]
            scores = self.model.predict(window)
            score = float(scores.get(self.model_name, max(scores.values()) if scores else 0.0))
            results.append(WakeWordResult(score=score, detected=bool(score >= th)))

        return results

    def reset(self) -> None:
        self._frame_buffer.clear()


def _create_livekit_wakeword(settings: Settings) -> BaseWakeWord:
    return LiveKitWakeWord(
        model_path=settings.wakeword_model_path,
        threshold=settings.wakeword_threshold,
        chunk_size=settings.wakeword_chunk_size,
        debounce=settings.wakeword_debounce,
    )


# Provider registry: open for extension, closed for modification
_WAKEWORD_REGISTRY: dict[str, Callable[[Settings], BaseWakeWord]] = {
    "livekit": _create_livekit_wakeword,
}


def register_wakeword_provider(
    name: str, factory: Callable[[Settings], BaseWakeWord]
) -> None:
    """Register a new wake word provider factory without altering existing code."""
    _WAKEWORD_REGISTRY[name.lower()] = factory


def get_wakeword_model(settings: Settings | None = None) -> BaseWakeWord:
    """Factory function to build and return the configured wake word model."""
    settings = settings or Settings()
    provider = settings.wakeword_provider.lower()

    builder = _WAKEWORD_REGISTRY.get(provider)
    if not builder:
        supported = list(_WAKEWORD_REGISTRY.keys())
        raise ValueError(
            f"Unsupported wake word provider '{provider}'. Supported: {supported}"
        )

    return builder(settings)
