import collections
import contextlib
import re
import threading
import io
import os
import time
import wave
import numpy as np
import pyaudio

from stt.model import get_stt_model
from vad.vad import get_vad_model
from tts.model import get_tts_model
from wakeword.wakeword import get_wakeword_model
from personal_assistant.config import Settings
from agent.graph import agent_graph
from agent.state import MessagesState
from langchain_core.messages import HumanMessage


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


def play_audio(wav_bytes: bytes, pa: pyaudio.PyAudio, stop_event: threading.Event | None = None):
    """Plays in-memory WAV audio bytes through the default speakers."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        out_stream = pa.open(
            format=pa.get_format_from_width(wf.getsampwidth()),
            channels=wf.getnchannels(),
            rate=wf.getframerate(),
            output=True,
        )
        try:
            frames = wf.readframes(1024)
            while frames and not (stop_event and stop_event.is_set()):
                out_stream.write(frames)
                frames = wf.readframes(1024)
        finally:
            out_stream.stop_stream()
            out_stream.close()


def play_with_barge_in(wav_bytes: bytes, pa: pyaudio.PyAudio, stream, vad):
    """Plays audio while monitoring the mic; stops early if the user speaks."""
    stop_event = threading.Event()
    thread = threading.Thread(target=play_audio, args=(wav_bytes, pa, stop_event), daemon=True)
    thread.start()
    speech_counter = 0
    start = time.time()
    while thread.is_alive():
        try:
            chunk = stream.read(CHUNK, exception_on_overflow=False)
        except Exception:
            break
        if time.time() - start > 0.4 and vad.is_speech(chunk):
            speech_counter += 1
            if speech_counter >= 3:
                stop_event.set()
        else:
            speech_counter = 0
    thread.join()


def main():
    # ---------------------------------------------------------
    # 1. Audio Stream Parameters
    # ---------------------------------------------------------
    FORMAT = pyaudio.paInt16       # 16-bit PCM (2 bytes per sample)
    CHANNELS = 1                  # Mono audio
    RATE = 16000                  # 16 kHz sample rate (native to Silero VAD & Whisper)
    CHUNK = 1280                   # 512 samples per frame (32 ms duration at 16kHz)

    # ---------------------------------------------------------
    # 2. VAD Detection Parameters
    # ---------------------------------------------------------
    # Number of chunks of consecutive silence required to consider speech ended
    # 32 chunks * 32 ms per chunk = ~1.0 second of silence
    SILENCE_THRESHOLD_CHUNKS = 13

    # Ring buffer keeping the last ~320ms (10 chunks) of audio before speech was confirmed.
    # This prevents cutting off the first syllable of words.
    PRE_SPEECH_BUFFER_CHUNKS = 10
    pre_speech_buffer = collections.deque(maxlen=PRE_SPEECH_BUFFER_CHUNKS)

    settings = Settings()
    print("Initializing VAD and STT models...")
    vad = get_vad_model(settings=settings)
    stt = get_stt_model(settings=settings)
    print("Models initialized successfully!\n")
    tts_model = get_tts_model(settings=settings)
    wakeword_model = get_wakeword_model(settings=settings)
    threshold = settings.wakeword_threshold

    wake_wordk_detected = False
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
    followup_deadline: float | None = None

    try:
        while True:
            chunk = stream.read(CHUNK, exception_on_overflow=False)
            audio_buffer = np.frombuffer(chunk, dtype=np.int16)

            # Check if follow-up window timed out while waiting for user to speak
            if wake_wordk_detected and not is_speaking and followup_deadline is not None:
                if time.time() > followup_deadline:
                    print("\n[Assistant] 💤 Follow-up timeout. Returning to standby (say 'Miku' to wake me)...")
                    wake_wordk_detected = False
                    followup_deadline = None
                    silence_counter = 0
                    recorded_frames = []
                    pre_speech_buffer.clear()
                    wakeword_model.reset()

            # State 1: Idle Standby — Listen for wake word
            if not wake_wordk_detected:
                result = wakeword_model.predict(audio_buffer, threshold=threshold)
                if result.detected:
                    print("\n✨ [Wake Word Detected!] 'Miku' recognized.")
                    wake_wordk_detected = True
                    audio_bytes = tts_model.synthesize_to_bytes("hello")
                    play_with_barge_in(audio_bytes, p, stream, vad)
                    pre_speech_buffer.clear()
                    wakeword_model.reset()
                    followup_deadline = time.time() + settings.followup_initial_seconds  # initial query window
                    print("🎤 [Listening for your request...]")
                else:
                    # Keep short pre-speech rolling buffer
                    pre_speech_buffer.append(chunk)

            # State 2: Active / Awake — Listen directly for user speech via VAD
            else:
                speech_detected = vad.is_speech(chunk)

                if speech_detected:
                    if not is_speaking:
                        print("\n[VAD] 🗣️ Speech detected! Listening...")
                        is_speaking = True
                        followup_deadline = None  # User started speaking, cancel timeout!
                        recorded_frames = list(pre_speech_buffer)

                    recorded_frames.append(chunk)
                    silence_counter = 0  # Reset silence counter while speech is active

                else:
                    if is_speaking:
                        # User is speaking, but this frame is silence (pause or end of utterance)
                        recorded_frames.append(chunk)
                        silence_counter += 1

                        # Finalize speech when enough consecutive silence frames occur
                        if silence_counter >= SILENCE_THRESHOLD_CHUNKS:
                            print("[VAD] 🤫 Silence detected. Finalizing audio...")

                            full_audio_bytes = b"".join(recorded_frames)

                            print("[STT] ⏳ Transcribing with Whisper...")
                            transcription = stt.transcribe(full_audio_bytes)
                            print(f"[STT Result]: {transcription}")

                            # Invoke agent graph with thread memory
                            state = MessagesState(messages=[HumanMessage(content=transcription)])
                            session_config = {"configurable": {"thread_id": "miku_voice_session"}}
                            response = agent_graph.invoke(state, config=session_config)
                            result = response["messages"][-1].content
                            print(f"[AGENT]: {result}")
                            print("-" * 40)

                            print("[TTS] Synthesizing response...")
                            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", result) if s.strip()]
                            if not sentences:
                                sentences = [result]
                            for sentence in sentences:
                                audio_bytes = tts_model.synthesize_to_bytes(sentence)
                                play_with_barge_in(audio_bytes, p, stream, vad)

                            # Clear buffers after speaking so Miku doesn't hear herself
                            pre_speech_buffer.clear()
                            wakeword_model.reset()

                            # Inspect agent state: did Miku ask a question or confirmation?
                            awaiting_reply = response.get("awaiting_reply", False)
                            if awaiting_reply or "?" in result:
                                print("🎤 [Awaiting confirmation/reply... Speak directly without saying wake word! (8s window)]")
                                wake_wordk_detected = True
                                followup_deadline = time.time() + settings.followup_awaiting_reply_seconds
                            else:
                                print("🎤 [Follow-up window open for 4 seconds...]")
                                wake_wordk_detected = True
                                followup_deadline = time.time() + settings.followup_default_seconds

                            # Reset audio capture state for next phrase
                            is_speaking = False
                            recorded_frames = []
                            silence_counter = 0
                    else:
                        # Idle ambient chunks while waiting for user to start speaking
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
