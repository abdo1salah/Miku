import collections
import contextlib
import os

import pyaudio

from personal_assistant.stt.model import get_stt_model
from personal_assistant.vad.vad import get_vad_model


@contextlib.contextmanager
def suppress_c_stderr():
    """Suppresses ALSA / JACK C-level error messages during PyAudio initialization."""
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
    # ---------------------------------------------------------
    # 1. Audio Stream Parameters
    # ---------------------------------------------------------
    FORMAT = pyaudio.paInt16       # 16-bit PCM (2 bytes per sample)
    CHANNELS = 1                  # Mono audio
    RATE = 16000                  # 16 kHz sample rate (native to Silero VAD & Whisper)
    CHUNK = 512                   # 512 samples per frame (32 ms duration at 16kHz)

    # ---------------------------------------------------------
    # 2. VAD Detection Parameters
    # ---------------------------------------------------------
    # Number of chunks of consecutive silence required to consider speech ended
    # 32 chunks * 32 ms per chunk = ~1.0 second of silence
    SILENCE_THRESHOLD_CHUNKS = 32

    # Ring buffer keeping the last ~320ms (10 chunks) of audio before speech was confirmed.
    # This prevents cutting off the first syllable of words.
    PRE_SPEECH_BUFFER_CHUNKS = 10
    pre_speech_buffer = collections.deque(maxlen=PRE_SPEECH_BUFFER_CHUNKS)

    print("Initializing VAD and STT models...")
    vad = get_vad_model()
    stt = get_stt_model()
    print("Models initialized successfully!\n")

    # ---------------------------------------------------------
    # 3. Open PyAudio Microphone Stream
    # ---------------------------------------------------------
    with suppress_c_stderr():
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )

    print("=" * 60)
    print("🎤 Microphone is LIVE. Start speaking into your mic...")
    print("Press Ctrl+C anytime to stop.")
    print("=" * 60)

    is_speaking = False
    recorded_frames: list[bytes] = []
    silence_counter = 0

    try:
        while True:
            # Read 512 samples (1024 bytes) from the microphone
            chunk = stream.read(CHUNK, exception_on_overflow=False)

            # Check if this 32ms chunk contains speech
            speech_detected = vad.is_speech(chunk)

            if speech_detected:
                if not is_speaking:
                    # Transition: user started speaking
                    print("\n[VAD] 🗣️ Speech detected! Listening...")
                    is_speaking = True
                    # Include the audio from right before speech started so we don't clip words
                    recorded_frames = list(pre_speech_buffer)

                recorded_frames.append(chunk)
                silence_counter = 0  # Reset silence counter since speech is active

            else:
                if is_speaking:
                    # User is in speech mode, but this chunk is silent (pause between words or end)
                    recorded_frames.append(chunk)
                    silence_counter += 1

                    # Check if silence has lasted long enough to finalize speech
                    if silence_counter >= SILENCE_THRESHOLD_CHUNKS:
                        print("[VAD] 🤫 Silence detected. Finalizing audio...")
                        print("[STT] ⏳ Transcribing with Whisper...")

                        # Combine all captured chunks into raw 16-bit PCM bytes
                        full_audio_bytes = b"".join(recorded_frames)

                        # Feed audio directly to STT
                        transcription = stt.transcribe(full_audio_bytes)
                        print(f"[STT Result]: \"{transcription}\"\n")
                        print("-" * 40)
                        print("Waiting for speech...")

                        # Reset state for next phrase
                        is_speaking = False
                        recorded_frames = []
                        silence_counter = 0
                        pre_speech_buffer.clear()
                else:
                    # Idle listening: keep rolling buffer of ambient chunks
                    pre_speech_buffer.append(chunk)

    except KeyboardInterrupt:
        print("\nStopping microphone stream...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("Microphone closed cleanly.")


if __name__ == "__main__":
    main()
