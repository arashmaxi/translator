#!/usr/bin/env python3
"""
Robust Voice Chatbot with Whisper + Chatterbox TTS + Ollama
- Keeps microphone-friendly settings from the working script (blocksize=FRAME_SIZE, blocking queue put)
- Bounded worker/processing flow and Ollama session retries retained from the robust version
- Graceful shutdown
"""

import asyncio
import threading
import queue
import time
import sys
import signal
from collections import deque

import numpy as np
import sounddevice as sd
import webrtcvad
import requests
from requests.adapters import HTTPAdapter, Retry

import torch
import whisper
from safetensors.torch import load_file as load_safetensors
from chatterbox_git.src.chatterbox import mtl_tts

# ------------------------- CONFIG -------------------------
SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)  # samples per 30ms
SILENCE_MS = 1000
SILENCE_FRAMES = SILENCE_MS // FRAME_MS
VAD_MODE = 3
RMS_THRESHOLD = 0.1  # same as your working script

# Audio queue settings
# Restored to unbounded queue to match the working behavior you reported
audio_q = queue.Queue()

# Blocksize restored to FRAME_SIZE (same as original working script)
BLOCKSIZE = FRAME_SIZE

# Ollama / network
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120  # seconds
OLLAMA_RETRIES = 3

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TTS
TTS_RETRY_ATTEMPTS = 2

# ------------------------- GLOBALS -------------------------
vad = webrtcvad.Vad(VAD_MODE)
_stop_event = threading.Event()

# Persistent requests session with retry/backoff
_session = requests.Session()
_retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset(["POST", "GET"]),
)
_adapter = HTTPAdapter(max_retries=_retry_strategy)
_session.mount("http://", _adapter)
_session.mount("https://", _adapter)

# ------------------------- AUDIO CALLBACK -------------------------
def audio_callback(indata, frames, time_info, status):
    """Very fast audio callback. Use blocking put (as in working script)."""
    if status:
        print("InputStream status:", status)
    # copy to ensure memory safety
    try:
        audio_q.put(indata.copy())  # blocking put (matches original working code)
    except Exception:
        # rarely should happen; ignore to keep callback fast
        pass

def record_microphone(blocking=True):
    """Run InputStream; intended to run in a daemon thread.

    If blocking=True, this call will block until stop event is set.
    """
    try:
        with sd.InputStream(
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            blocksize=BLOCKSIZE,  # restored to FRAME_SIZE
            callback=audio_callback,
        ):
            if blocking:
                _stop_event.wait()
            else:
                while not _stop_event.is_set():
                    time.sleep(0.1)
    except Exception as e:
        print("Fatal audio input error:", e, file=sys.stderr)
        _stop_event.set()

# ------------------------- MODEL LOADING -------------------------
print("Loading Whisper...")
whisper_model = whisper.load_model("large-v3", device=DEVICE)
print("Whisper ready.")

print("Loading Chatterbox TTS...")
multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)

# Re-enable loading the safetensors state if you used it in the original script:
try:
    t3_state = load_safetensors("t3_fa.safetensors", device=DEVICE)
    multilingual_model.t3.load_state_dict(t3_state)
except Exception as e:
    # If the safetensors file doesn't exist or fails, fall back and continue.
    print("Warning: could not load t3 safetensors state (continuing):", e)

multilingual_model.t3.to(DEVICE).eval()
print("TTS ready.")


def preload_ollama_model(model_name="gemma3n:e2b"):
    print(f"Preloading Ollama model '{model_name}'...")

    try:
        payload = {
            "model": model_name,
            "prompt": "Hello",
            "stream": False
        }

        r = _session.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        print("Ollama model loaded and ready.")

    except Exception as e:
        print("‼ Failed to preload Ollama model:", e)


# Preload Ollama model to avoid first-request delay
preload_ollama_model("gemma3n:e2b")

# ------------------------- OLLAMA CHAT CLIENT -------------------------
conversation_history = []  # global
MAX_HISTORY = 10           # limit memory to last 10 exchanges


def ask_gemma(user_text: str, timeout: float = OLLAMA_TIMEOUT) -> str:
    global conversation_history

    # Update memory
    conversation_history.append({"role": "user", "content": user_text})

    # Keep memory size small
    if len(conversation_history) > MAX_HISTORY:
        conversation_history = conversation_history[-MAX_HISTORY:]

    # Build a plain text conversation prompt (Ollama-compatible)
    formatted = "System: Reply in short, clear, conversational answers.\n\n"
    for msg in conversation_history:
        formatted += f"{msg['role'].title()}: {msg['content']}\n"
    formatted += "Assistant:"

    payload = {
        "model": "gemma3n:e2b",
        "prompt": formatted,
        "stream": False
    }

    last_exc = None
    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            r = _session.post(OLLAMA_URL, json=payload, timeout=timeout)
            r.raise_for_status()
            response_text = r.json().get("response", "").strip()

            conversation_history.append({"role": "assistant", "content": response_text})
            return response_text
        except Exception as e:
            last_exc = e
            backoff = 2 ** (attempt - 1)
            print(f"⚠ Ollama attempt {attempt} failed: {e} — retrying in {backoff}s...")
            time.sleep(backoff)

    print("‼ Ollama failed after retries. Last error:", last_exc)
    return ""



# ------------------------- TTS HELPERS -------------------------
tts_lock = asyncio.Lock()

def _disable_alignment_analyzer_safely():
    try:
        patched = getattr(multilingual_model.t3, "patched_model", None)
        if patched is None:
            patched = multilingual_model.t3
        setattr(patched, "alignment_stream_analyzer", None)
        return True
    except Exception as e:
        print("Warning: could not disable alignment analyzer:", e)
        return False

def tts_generate_sync(text: str):
    return multilingual_model.generate(text, None)

async def speak(text: str):
    """Generate and play TTS without blocking the audio input callback."""
    text = (text or "...").strip()
    async with tts_lock:
        last_exc = None
        for attempt in range(1, TTS_RETRY_ATTEMPTS + 1):
            try:
                wav = await asyncio.to_thread(tts_generate_sync, text)
                audio = wav.squeeze(0)
                audio_np = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
                # Use sd.play + sd.wait on a background thread to avoid blocking event loop
                await asyncio.to_thread(sd.play, audio_np, getattr(multilingual_model, "sr", SAMPLE_RATE))
                await asyncio.to_thread(sd.wait)
                return
            except Exception as e:
                print(f"⚠ TTS attempt {attempt} failed:", e)
                last_exc = e
                if _disable_alignment_analyzer_safely():
                    print("⚠ Alignment analyzer disabled. Retrying...")
        print("‼ TTS failed after retries. Last error:", last_exc)

# ------------------------- VAD UTIL -------------------------
def is_speech(frame: np.ndarray) -> bool:
    """Return True if frame passes RMS threshold and webrtcvad.

    Expect frame as float32 numpy array with shape (N, ) or (N, 1).
    """
    try:
        arr = np.asarray(frame, dtype=np.float32).flatten()
        rms = float(np.sqrt(np.mean(arr ** 2)))
        if rms < RMS_THRESHOLD:
            return False
        pcm16 = (arr * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return vad.is_speech(pcm16, SAMPLE_RATE)
    except Exception:
        return False

# ------------------------- PROCESS UTTERANCE WORKER -------------------------
async def process_utterance(audio_np: np.ndarray):
    """Take a 1D float32 numpy audio array and run transcription -> chat -> tts."""
    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()

    # Safety: ensure range -1..1
    maxv = np.abs(audio_np).max() if audio_np.size else 0.0
    if maxv > 1.5:
        audio_np = audio_np / maxv

    # Transcribe with Whisper
    user_text = ""
    try:
        result = whisper_model.transcribe(audio_np, fp16=False)
        user_text = result.get("text", "").strip()
    except Exception as e:
        print("Whisper transcription error:", e)

    if not user_text:
        print("No speech recognized. Skipping.")
        return

    print("📝 Recognized:", user_text)

    # Ollama / chat
    try:
        response = ask_gemma(user_text)
        if not response.strip():
            response = "Sorry, I couldn't get a response."
    except Exception as e:
        print("Ollama error:", e)
        response = "Sorry, I couldn't get a response."

    print("Gemma:", response)

    # TTS (await so we don't overlap responses)
    await speak(response)
    print("Ready for next speech...\n")

# ------------------------- MAIN CHAT LOOP (consumer) -------------------------
async def chat_loop():
    print("🎧 Ready. Speak to chat. Press Ctrl+C to exit.")
    collecting = False
    audio_buffer = []
    silence_counter = 0

    while True:
        # blocking get like original script
        chunk = audio_q.get().flatten()
        if len(chunk) == 0:
            continue

        speech = is_speech(chunk)

        if speech:
            silence_counter = 0
            if not collecting:
                collecting = True
                audio_buffer = []
                print("🎤 Speech started")
            audio_buffer.append(chunk)
        else:
            if collecting:
                silence_counter += 1
                audio_buffer.append(chunk)
                if silence_counter >= SILENCE_FRAMES:
                    collecting = False
                    print("🛑 Speech ended. Transcribing...")
                    try:
                        audio = np.concatenate(audio_buffer)
                    except Exception as e:
                        print("Error concatenating audio buffer:", e)
                        audio_buffer = []
                        continue
                    audio_buffer = []

                    # Transcribe with Whisper
                    try:
                        result = whisper_model.transcribe(audio, fp16=False)
                        user_text = result.get("text", "").strip()
                    except Exception as e:
                        print("Whisper transcription error:", e)
                        user_text = ""

                    if not user_text:
                        print("No speech recognized. Waiting for next input...")
                        continue

                    print("📝 Recognized:", user_text)

                    # Chatbot response
                    try:
                        response = ask_gemma(user_text)
                        if not response.strip():
                            response = "Sorry, I didn't catch that."
                    except Exception as e:
                        print("Ollama error:", e)
                        response = "Sorry, I could not get a response."

                    print("Gemma:", response)

                    # TTS output
                    await speak(response)
                    print("Ready for next speech...\n")

# ------------------------- GRACEFUL SHUTDOWN -------------------------
def _shutdown(signum=None, frame=None):
    print("Shutting down...")
    _stop_event.set()

# ------------------------- ENTRYPOINT -------------------------
if __name__ == "__main__":
    # install signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # start microphone thread
    mic_thread = threading.Thread(target=record_microphone, kwargs={"blocking": True}, daemon=True)
    mic_thread.start()

    # run asyncio chat loop
    try:
        asyncio.run(chat_loop())
    except KeyboardInterrupt:
        _shutdown()
    except Exception as e:
        print("Unexpected error in main loop:", e)
        _shutdown()

    # wait a moment for threads to finish
    time.sleep(0.2)
    print("Exited.")
