#!/usr/bin/env python3
"""
Robust Voice Chatbot with Whisper + Chatterbox TTS + Ollama
- Long-term memory via external file + relevance filtering
- Keeps microphone-friendly settings (blocksize=FRAME_SIZE, blocking queue put)
- Bounded worker/processing flow and Ollama session retries
- Graceful shutdown
"""

import asyncio
import threading
import queue
import time
import sys
import signal
import os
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
RMS_THRESHOLD = 0.1

# Audio queue
audio_q = queue.Queue()
BLOCKSIZE = FRAME_SIZE

# Ollama / network
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120
OLLAMA_RETRIES = 3

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TTS
TTS_RETRY_ATTEMPTS = 2

# Long-term memory file
MEMORY_FILE = "long_term_memory.txt"
MAX_RELEVANT_LINES = 20  # max lines retrieved for context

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

conversation_history = []  # short-term in-memory history
MAX_HISTORY = 10           # short-term history limit

# ------------------------- AUDIO CALLBACK -------------------------
def audio_callback(indata, frames, time_info, status):
    if status:
        print("InputStream status:", status)
    try:
        audio_q.put(indata.copy())
    except Exception:
        pass

def record_microphone(blocking=True):
    try:
        with sd.InputStream(
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            blocksize=BLOCKSIZE,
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
try:
    t3_state = load_safetensors("t3_fa.safetensors", device=DEVICE)
    multilingual_model.t3.load_state_dict(t3_state)
except Exception as e:
    print("Warning: could not load t3 safetensors state (continuing):", e)
multilingual_model.t3.to(DEVICE).eval()
print("TTS ready.")

def preload_ollama_model(model_name="gemma3n:e2b"):
    print(f"Preloading Ollama model '{model_name}'...")
    try:
        payload = {"model": model_name, "prompt": "Hello", "stream": False}
        r = _session.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        print("Ollama model loaded and ready.")
    except Exception as e:
        print("‼ Failed to preload Ollama model:", e)

preload_ollama_model("gemma3n:e2b")

# ------------------------- LONG-TERM MEMORY HELPERS -------------------------
def save_to_memory(role: str, text: str):
    """Append a line to the long-term memory file."""
    try:
        with open(MEMORY_FILE, "a", encoding="utf-8") as f:
            f.write(f"{role}: {text}\n")
    except Exception as e:
        print("Warning: failed to save to long-term memory:", e)

def retrieve_relevant_memory(user_text: str, max_lines=MAX_RELEVANT_LINES):
    """Retrieve relevant lines from memory file using keyword matching."""
    if not os.path.exists(MEMORY_FILE):
        return []

    user_words = set(user_text.lower().split())
    relevant_lines = []

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in reversed(lines):  # check newest first
            if len(relevant_lines) >= max_lines:
                break
            line_lower = line.lower()
            if any(word in line_lower for word in user_words):
                relevant_lines.append(line.strip())
    except Exception as e:
        print("Warning: failed to retrieve memory:", e)

    return list(reversed(relevant_lines))  # oldest first

# ------------------------- OLLAMA CHAT CLIENT -------------------------
def ask_gemma(user_text: str, timeout: float = OLLAMA_TIMEOUT) -> str:
    global conversation_history

    # Save user input to long-term memory
    save_to_memory("user", user_text)
    conversation_history.append({"role": "user", "content": user_text})

    # Short-term history pruning
    if len(conversation_history) > MAX_HISTORY:
        conversation_history = conversation_history[-MAX_HISTORY:]

    # Retrieve relevant long-term memory lines
    relevant_memory = retrieve_relevant_memory(user_text)
    memory_text = "\n".join(relevant_memory)

    # Build prompt
    formatted = "System: Reply in short, clear, conversational answers.\n\n"
    if memory_text:
        formatted += f"Long-term memory:\n{memory_text}\n\n"
    for msg in conversation_history:
        formatted += f"{msg['role'].title()}: {msg['content']}\n"
    formatted += "Assistant:"

    last_exc = None
    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            r = _session.post(OLLAMA_URL, json={"model": "gemma3n:e2b", "prompt": formatted, "stream": False}, timeout=timeout)
            r.raise_for_status()
            response_text = r.json().get("response", "").strip()
            if response_text:
                conversation_history.append({"role": "assistant", "content": response_text})
                save_to_memory("assistant", response_text)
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
    text = (text or "...").strip()
    async with tts_lock:
        last_exc = None
        for attempt in range(1, TTS_RETRY_ATTEMPTS + 1):
            try:
                wav = await asyncio.to_thread(tts_generate_sync, text)
                audio = wav.squeeze(0)
                audio_np = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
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
    try:
        arr = np.asarray(frame, dtype=np.float32).flatten()
        rms = float(np.sqrt(np.mean(arr ** 2)))
        if rms < RMS_THRESHOLD:
            return False
        pcm16 = (arr * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return vad.is_speech(pcm16, SAMPLE_RATE)
    except Exception:
        return False

# ------------------------- PROCESS UTTERANCE -------------------------
async def process_utterance(audio_np: np.ndarray):
    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()
    maxv = np.abs(audio_np).max() if audio_np.size else 0.0
    if maxv > 1.5:
        audio_np = audio_np / maxv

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
    try:
        response = ask_gemma(user_text)
        if not response.strip():
            response = "Sorry, I couldn't get a response."
    except Exception as e:
        print("Ollama error:", e)
        response = "Sorry, I couldn't get a response."

    print("Gemma:", response)
    await speak(response)
    print("Ready for next speech...\n")

# ------------------------- MAIN CHAT LOOP -------------------------
async def chat_loop():
    print("🎧 Ready. Speak to chat. Press Ctrl+C to exit.")
    collecting = False
    audio_buffer = []
    silence_counter = 0

    while True:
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
                    await process_utterance(audio)

# ------------------------- GRACEFUL SHUTDOWN -------------------------
def _shutdown(signum=None, frame=None):
    print("Shutting down...")
    _stop_event.set()

# ------------------------- ENTRYPOINT -------------------------
if __name__ == "__main__":
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    mic_thread = threading.Thread(target=record_microphone, kwargs={"blocking": True}, daemon=True)
    mic_thread.start()

    try:
        asyncio.run(chat_loop())
    except KeyboardInterrupt:
        _shutdown()
    except Exception as e:
        print("Unexpected error in main loop:", e)
        _shutdown()

    time.sleep(0.2)
    print("Exited.")
