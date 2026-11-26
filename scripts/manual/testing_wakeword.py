import contextlib
import os
import sys

import numpy as np
import pyaudio

from personal_assistant.config import Settings
from personal_assistant.vad.vad import get_vad_model
from personal_assistant.wakeword.wakeword import get_wakeword_model


@contextlib.contextmanager
def suppress_c_stderr():
    """Suppresses ALSA / JACK C-level warnings during PyAudio initialization."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


def main():
    settings = Settings()
    # Allow overriding threshold via CLI arg (e.g., `python testing_wakeword.py 0.12`)
    threshold = float(sys.argv[1]) if len(sys.argv) > 1 else settings.wakeword_threshold

    print("Loading models (Wake Word & Silero VAD)...")
    ww = get_wakeword_model(settings)
    ww.threshold = threshold
    vad = get_vad_model(settings)
    chunk_size = ww.chunk_size  # 1280 samples (~80ms at 16kHz)
    print(f"Models loaded! Chunk size: {chunk_size} samples | Active threshold: {threshold:.2f}")

    with suppress_c_stderr():
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=chunk_size,
        )

    print("=" * 80)
    print(f"🎤 Wake Word detection + VAD monitoring is LIVE (Threshold: {threshold:.2f}).")
    print("Say 'Miku' or 'Hey Miku' into your mic...")
    print("Tip: You can test different thresholds anytime via: python src/testing/testing_wakeword.py <val>")
    print("Press Ctrl+C anytime to stop.")
    print("=" * 80)

    peak_score = 0.0

    try:
        while True:
            audio_bytes = stream.read(chunk_size, exception_on_overflow=False)
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16)

            # 1. Calculate RMS audio volume to monitor microphone input
            rms_vol = int(np.sqrt(np.mean(audio_data.astype(float) ** 2)))

            # 2. Check Silero VAD voice activity probability
            vad_prob = vad.get_speech_probability(audio_data)
            vad_status = "🗣️ Speech " if vad_prob >= 0.5 else "🤫 Silence"

            # 3. Run Wake Word prediction
            result = ww.predict(audio_data, threshold=threshold)
            score = result.score
            if score > peak_score:
                peak_score = score

            # Visual progress bar with threshold marker '│'
            bar_len = 20
            filled = int(bar_len * min(score, 1.0))
            th_idx = min(int(bar_len * threshold), bar_len - 1)
            bar_chars = ["█" if i < filled else "░" for i in range(bar_len)]
            if filled <= th_idx:
                bar_chars[th_idx] = "│"
            bar = "".join(bar_chars)

            # Live status line updated continuously in-place
            print(
                f"\r[Vol: {rms_vol:4d}] | [VAD: {vad_status} ({vad_prob:.2f})] | Score: {score:.4f} (th:{threshold:.2f}) [{bar}] | Peak: {peak_score:.4f}",
                end="",
                flush=True,
            )

            # Trigger on detection
            if result.detected:
                print(
                    f"\n✨ [Wake Word DETECTED!] Score: {score:.4f} >= {threshold:.2f} | Peak: {peak_score:.4f} | VAD: {vad_prob:.2f}\n"
                )
                ww.reset()
                peak_score = 0.0

    except KeyboardInterrupt:
        print("\n\nStopping wake word listener...")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()
        print("Microphone closed cleanly.")


if __name__ == "__main__":
    main()
