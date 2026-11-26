from pathlib import Path

from personal_assistant.tts.model import get_tts_model

if __name__ == "__main__":
    output_path = Path(__file__).parent / "audio" / "test_tts.wav"
    text = "Hello! I am Miku, your personal assistant. Everything is working smoothly."
    
    tts = get_tts_model()
    saved_path = tts.synthesize_to_file(text, output_path)
    print(f"Generated audio saved to: {saved_path} ({saved_path.stat().st_size} bytes)")
