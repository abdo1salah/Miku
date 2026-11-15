from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    # LLM Settings
    model_provider: Literal["ollama", "openai", "anthropic"] = Field(default="ollama")
    ollama_model: str = Field(default="qwen3:4b-instruct-32k")
    ollama_ocr_model: str = Field(default="glm-ocr:latest")
    ollama_base_url: str = Field(default="http://localhost:11434")

    # STT Settings
    stt_provider: str = Field(default="whisper")
    whisper_model_path: Path = Field(default=PROJECT_ROOT / "models" / "base.en.pt")
    whisper_device: str = Field(default="cpu")

    # TTS Settings
    tts_provider: str = Field(default="piper")
    piper_model_path: Path = Field(
        default=PROJECT_ROOT / "models" / "en_US-lessac-medium.onnx"
    )

    # VAD Settings
    vad_provider: str = Field(default="silero")
    vad_threshold: float = Field(default=0.5)
    vad_sampling_rate: int = Field(default=16000)
    vad_use_onnx: bool = Field(default=True)

    # Wake Word Settings
    wakeword_provider: str = Field(default="livekit")

    # Conversation timing
    followup_initial_seconds: float = Field(default=6.0)
    followup_awaiting_reply_seconds: float = Field(default=8.0)
    followup_default_seconds: float = Field(default=4.0)
    wakeword_model_path: Path = Field(
        default=PROJECT_ROOT / "models" / "miku.onnx"
    )
    wakeword_threshold: float = Field(default=0.15)
    wakeword_chunk_size: int = Field(default=1280)
    wakeword_debounce: float = Field(default=2.0)
