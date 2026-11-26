"""Faster-Whisper STT provider — CTranslate2-accelerated Whisper inference."""

from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from personal_assistant.config import Settings
from personal_assistant.stt.model import BaseSTT


class FasterWhisperSTT(BaseSTT):
    """CTranslate2-based Whisper STT implementation (faster-whisper)."""

    def __init__(self, model_size: str = "distil-large-v3", device: str = "cpu"):
        self.device = device
        self.model_size = model_size

        # float16 is only supported on CUDA; use int8 on CPU for speed
        compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=compute_type)

    def transcribe(self, audio: Any, **kwargs: Any) -> str:
        # If raw 16-bit PCM bytes are provided (e.g. from PyAudio mic stream), convert to float32 ndarray
        if isinstance(audio, bytes):
            audio = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0

        segments, _info = self.model.transcribe(audio, **kwargs)

        # Iterate the segments generator and join all text
        text = "".join(segment.text for segment in segments)
        return text.strip()


def _create_faster_whisper_stt(settings: Settings) -> BaseSTT:
    return FasterWhisperSTT(
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
    )
