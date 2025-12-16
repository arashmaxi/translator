#!/usr/bin/env python3
"""
Real-time Persian <-> English Voice Translator
- Single-mode translator (no chat/history)
- Whisper for ASR + language detection
- Ollama for translation prompts (local API)
- Chatterbox TTS for audio output
- VAD + RMS thresholding for microphone friendliness
- Pre-run model test (no history)
- Robust network session with retries, graceful shutdown
"""

import asyncio
import threading
import queue
import time
import sys
import signal
import os

from typing import Optional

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
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)
SILENCE_MS = 1000
SILENCE_FRAMES = SILENCE_MS // FRAME_MS
VAD_MODE = 3
RMS_THRESHOLD = 0.06

audio_q = queue.Queue()
BLOCKSIZE = FRAME_SIZE

# Ollama
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 60
OLLAMA_RETRIES = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TTS_RETRY_ATTEMPTS = 2

vad = webrtcvad.Vad(VAD_MODE)
_stop_event = threading.Event()

# ------------------------- REQUESTS SESSION -------------------------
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
print("Loading Whisper model...")
whisper_model = whisper.load_model("large-v3", device=DEVICE)
print("Whisper ready.")

print("Loading Chatterbox TTS...")
multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)

try:
    t3_state_path = "t3_fa.safetensors"
    if os.path.exists(t3_state_path):
        t3_state = load_safetensors(t3_state_path, device=DEVICE)
        multilingual_model.t3.load_state_dict(t3_state)
except Exception as e:
    print("Warning: could not load Persian TTS state:", e)

multilingual_model.t3.to(DEVICE).eval()
print("TTS ready.")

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

tts_lock = asyncio.Lock()

async def speak(text: str):
    text = (text or "...").strip()
    async with tts_lock:
        last_exc = None
        for attempt in range(1, TTS_RETRY_ATTEMPTS + 1):
            try:
                wav = await asyncio.to_thread(tts_generate_sync, text)
                audio = wav.squeeze(0)
                audio_np = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
                await asyncio.to_thread(
                    sd.play,
                    audio_np,
                    getattr(multilingual_model, "sr", SAMPLE_RATE),
                )
                await asyncio.to_thread(sd.wait)
                return
            except Exception as e:
                print(f"⚠ TTS attempt {attempt} failed:", e)
                last_exc = e
                if _disable_alignment_analyzer_safely():
                    print("⚠ Alignment analyzer disabled. Retrying...")
        print("‼ TTS failed after retries:", last_exc)

# ------------------------- OLLAMA TRANSLATION -------------------------
def translate_via_ollama(text: str, src_label: str, tgt_label: str) -> str:
    prompt = (
        f"You are a translator. Translate the following text from {src_label} to {tgt_label}.\n"
        f"Return only the translated text (no explanations):\n\n"
        f"### TEXT >>>\n{text}\n\n### TRANSLATION >>>"
    )

    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            r = _session.post(
                OLLAMA_URL,
                json={
                    "model": "gemma3n:e2b",
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=OLLAMA_TIMEOUT,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            backoff = 2 ** (attempt - 1)
            print(f"⚠ Ollama attempt {attempt} failed: {e} — retrying in {backoff}s")
            time.sleep(backoff)

    print("‼ Ollama translation failed.")
    return ""

# ------------------------- VAD -------------------------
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

# ------------------------- ASR + TRANSLATION -------------------------
async def process_utterance(audio_np: np.ndarray):
    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()
    if audio_np.size == 0:
        return

    if np.abs(audio_np).max() > 1.5:
        audio_np /= np.abs(audio_np).max()

    try:
        result = whisper_model.transcribe(audio_np, fp16=False)
    except Exception as e:
        print("Whisper error:", e)
        return

    text = result.get("text", "").strip()
    lang = result.get("language", "")

    if not text:
        return

    print(f"📝 Recognized ({lang}): {text}")

    if lang == "fa":
        src, tgt = "Persian", "English"
    elif lang == "en":
        src, tgt = "English", "Persian"
    else:
        await speak("Only Persian and English are supported.")
        return

    translation = translate_via_ollama(text, src, tgt)
    if not translation:
        await speak("Translation failed.")
        return

    print(f"➡ Translation ({src}→{tgt}): {translation}")
    await speak(translation)

# ------------------------- PRE-RUN TEST -------------------------
def pre_run_test():
    print("Running pre-run tests...")
    try:
        _ = tts_generate_sync("test")
        print("✓ TTS OK")
    except Exception as e:
        print("‼ TTS test failed:", e)

    try:
        silence = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        whisper_model.transcribe(silence, fp16=False)
        print("✓ Whisper OK")
    except Exception as e:
        print("‼ Whisper test failed:", e)

# ------------------------- MAIN LOOP -------------------------
async def translator_loop():
    print("🎧 Translator running: speak in Persian or English. Ctrl+C to exit.")
    collecting = False
    audio_buffer = []
    silence_counter = 0

    while not _stop_event.is_set():
        try:
            chunk = audio_q.get(timeout=0.1).flatten()
        except Exception:
            await asyncio.sleep(0.01)
            continue

        if is_speech(chunk):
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
                    print("🛑 Speech ended")
                    audio = np.concatenate(audio_buffer)
                    audio_buffer = []
                    await process_utterance(audio)

# ------------------------- SHUTDOWN -------------------------
def _shutdown(signum=None, frame=None):
    print("Shutting down...")
    _stop_event.set()

# ------------------------- ENTRYPOINT -------------------------
if __name__ == "__main__":
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    pre_run_test()

    mic_thread = threading.Thread(
        target=record_microphone,
        kwargs={"blocking": True},
        daemon=True,
    )
    mic_thread.start()

    try:
        asyncio.run(translator_loop())
    except KeyboardInterrupt:
        _shutdown()

    time.sleep(0.2)
    print("Exited.")
