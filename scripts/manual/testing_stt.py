from pathlib import Path

from personal_assistant.stt.model import get_stt_model

if __name__ == "__main__":
    audio_path = Path(__file__).parent / "audio" / "miku_short.wav"
    stt = get_stt_model()
    transcription = stt.transcribe(str(audio_path))
    print(transcription)
