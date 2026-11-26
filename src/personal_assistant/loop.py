import collections
import contextlib
import io
import os
import re
import threading
import time
import wave

import numpy as np
import pyaudio
from langchain_core.messages import HumanMessage

from personal_assistant.agent.graph import agent_graph
from personal_assistant.agent.graph import session_config as make_session_config
from personal_assistant.agent.state import MessagesState
from personal_assistant.config import Settings
from personal_assistant.speech_text import shorten_for_speech
from personal_assistant.stt.model import get_stt_model
from personal_assistant.tts.model import get_tts_model
from personal_assistant.vad.vad import get_vad_model
from personal_assistant.wakeword.wakeword import get_wakeword_model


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


_playback_lock = threading.Lock()
_active_stop_event: threading.Event | None = None
_active_playback_thread: threading.Thread | None = None
_active_out_stream = None


def stop_active_playback(timeout: float = 1.0) -> None:
    """Signals the current playback to stop and waits briefly for it to exit."""
    global _active_stop_event, _active_playback_thread, _active_out_stream
    with _playback_lock:
        event = _active_stop_event
        thread = _active_playback_thread
        out_stream = _active_out_stream
    if event is not None:
        event.set()
    if out_stream is not None:
        try:
            out_stream.abort()
        except Exception:
            pass
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)


def play_audio(wav_bytes: bytes, pa: pyaudio.PyAudio, stop_event: threading.Event | None = None):
    """Plays in-memory WAV audio bytes through the default speakers."""
    global _active_out_stream
    out_stream = None
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            out_stream = pa.open(
                format=pa.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True,
            )
            with _playback_lock:
                _active_out_stream = out_stream
            frames = wf.readframes(1024)
            while frames and not (stop_event and stop_event.is_set()):
                try:
                    out_stream.write(frames)
                except OSError:
                    break
                frames = wf.readframes(1024)
    except OSError:
        pass
    finally:
        if out_stream is not None:
            if stop_event and stop_event.is_set():
                try:
                    out_stream.abort()
                except Exception:
                    pass
            try:
                out_stream.stop_stream()
            except Exception:
                pass
            try:
                out_stream.close()
            except Exception:
                pass
            with _playback_lock:
                if _active_out_stream is out_stream:
                    _active_out_stream = None


def speak_response(
    sentences: list[str],
    tts_model,
    pa: pyaudio.PyAudio,
    stream,
    vad,
    chunk_size: int = 1280,
    barge_in_threshold: float | None = None,
) -> tuple[bool, list[bytes]]:
    """Plays sentences while monitoring the mic.

    Returns (interrupted, captured_frames). If interrupted, captured_frames
    contains the audio that triggered the barge-in so it can be transcribed.
    """
    global _active_stop_event, _active_playback_thread

    captured_frames: list[bytes] = []
    interrupted = False

    for sentence in sentences:
        audio_bytes = tts_model.synthesize_to_bytes(sentence)
        stop_event = threading.Event()
        thread = threading.Thread(
            target=play_audio, args=(audio_bytes, pa, stop_event), daemon=True
        )
        with _playback_lock:
            _active_stop_event = stop_event
            _active_playback_thread = thread
        thread.start()

        speech_counter = 0
        start = time.time()
        while thread.is_alive():
            try:
                chunk = stream.read(chunk_size, exception_on_overflow=False)
            except Exception as e:
                print(f"[Barge-in] Microphone read failed: {e}")
                break

            if time.time() - start > 0.2 and vad.is_speech(chunk, threshold=barge_in_threshold):
                speech_counter += 1
                captured_frames.append(chunk)
                if speech_counter >= 3:
                    stop_event.set()
                    interrupted = True
                    break
            else:
                speech_counter = 0

        thread.join()
        with _playback_lock:
            _active_stop_event = None
            _active_playback_thread = None
        if interrupted:
            break

    return interrupted, captured_frames


def main(session_id: str = "miku_voice_session"):
    session_config = make_session_config(session_id)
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
                    play_audio(audio_bytes, p)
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
                            try:
                                response = agent_graph.invoke(state, config=session_config)
                            except Exception as exc:
                                print(f"[AGENT] Error: {exc}")
                                print("-" * 40)
                                pre_speech_buffer.clear()
                                wakeword_model.reset()
                                is_speaking = False
                                recorded_frames = []
                                silence_counter = 0
                                wake_wordk_detected = False
                                followup_deadline = None
                                continue
                            result = shorten_for_speech(
                                response["messages"][-1].content
                            )
                            print(f"[AGENT]: {result}")
                            print("-" * 40)

                            print("[TTS] Synthesizing response...")
                            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", result) if s.strip()]
                            if not sentences:
                                sentences = [result]
                            interrupted, captured_frames = speak_response(
                                sentences,
                                tts_model,
                                p,
                                stream,
                                vad,
                                chunk_size=CHUNK,
                                barge_in_threshold=settings.barge_in_threshold,
                            )

                            # Clear buffers after speaking so Miku doesn't hear herself
                            pre_speech_buffer.clear()
                            wakeword_model.reset()

                            if interrupted:
                                print("🎤 [Barge-in] Interrupted. Listening for your request...")
                                wake_wordk_detected = True
                                is_speaking = True
                                recorded_frames = captured_frames
                                silence_counter = 0
                                followup_deadline = None
                                continue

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
        stop_active_playback()
        with suppress_c_stderr():
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
            try:
                p.terminate()
            except Exception:
                pass
        print("Microphone closed cleanly.")


if __name__ == "__main__":
    main()
