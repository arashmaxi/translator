#!/usr/bin/env python3
"""
Real-time Persian <-> Arabic Voice Translator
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
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)  # samples per frame (30ms)
SILENCE_MS = 1000
SILENCE_FRAMES = SILENCE_MS // FRAME_MS
VAD_MODE = 3
RMS_THRESHOLD = 0.06  # tune: higher -> less sensitive

# Audio queue
audio_q = queue.Queue()
BLOCKSIZE = FRAME_SIZE

# Ollama / network
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 60
OLLAMA_RETRIES = 3

# Device for models
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TTS
TTS_RETRY_ATTEMPTS = 2

# Globals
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
# choose a small/medium model depending on your resources; using "small" balances accuracy/speed
whisper_model = whisper.load_model("large-v3", device=DEVICE)
print("Whisper ready.")

print("Loading Chatterbox TTS...")
multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
try:
    # try loading your language TTS safetensors if present (non-fatal if missing)
    t3_state_path = "t3_fa.safetensors"
    if os.path.exists(t3_state_path):
        t3_state = load_safetensors(t3_state_path, device=DEVICE)
        multilingual_model.t3.load_state_dict(t3_state)
except Exception as e:
    print("Warning: could not load t3 safetensors state (continuing):", e)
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
                # Use threads to avoid blocking event loop on sd.play/wait
                await asyncio.to_thread(sd.play, audio_np, getattr(multilingual_model, "sr", SAMPLE_RATE))
                await asyncio.to_thread(sd.wait)
                return
            except Exception as e:
                print(f"⚠ TTS attempt {attempt} failed:", e)
                last_exc = e
                if _disable_alignment_analyzer_safely():
                    print("⚠ Alignment analyzer disabled. Retrying...")
        print("‼ TTS failed after retries. Last error:", last_exc)

# ------------------------- OLLAMA TRANSLATION -------------------------
def translate_via_ollama(text: str, src_label: str, tgt_label: str, timeout: float = OLLAMA_TIMEOUT) -> str:
    """
    Use Ollama to translate. src_label/tgt_label are human-readable (e.g. 'Persian', 'Arabic').
    The prompt instructs the model to return only the translation.
    """
    prompt = (
        f"You are a translator. Translate the following text from {src_label} to {tgt_label}.\n"
        f"Return only the translated text (no explanations, no extra commentary):\n\n"
        f"### TEXT >>>\n{text}\n\n### TRANSLATION >>>"
    )
    last_exc = None
    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            r = _session.post(OLLAMA_URL, json={"model": "gemma3n:e2b", "prompt": prompt, "stream": False}, timeout=timeout)
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            last_exc = e
            backoff = 2 ** (attempt - 1)
            print(f"⚠ Ollama attempt {attempt} failed: {e} — retrying in {backoff}s...")
            time.sleep(backoff)
    print("‼ Ollama failed after retries. Last error:", last_exc)
    return ""

# ------------------------- VAD + SPEECH CHECK -------------------------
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

# ------------------------- ASR & TRANSLATION PROCESS -------------------------
async def process_utterance(audio_np: np.ndarray):
    """
    Transcribe with Whisper, detect language, translate Persian<->Arabic, speak result.
    """
    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()
    if audio_np.size == 0:
        return

    # Normalize if necessary
    maxv = np.abs(audio_np).max() if audio_np.size else 0.0
    if maxv > 1.5:
        audio_np = audio_np / maxv

    # Transcribe
    try:
        result = whisper_model.transcribe(audio_np, fp16=False)
    except Exception as e:
        print("Whisper transcription error:", e)
        return

    user_text = result.get("text", "").strip()
    detected_lang = result.get("language", "")  # whisper uses codes: 'fa', 'ar', 'en', etc.

    if not user_text:
        print("No speech recognized.")
        return

    print(f"📝 Recognized ({detected_lang}): {user_text}")

    # Translate only Persian <-> Arabic
    if detected_lang == "fa":
        src, tgt = "Persian", "Arabic"
    elif detected_lang == "ar":
        src, tgt = "Arabic", "Persian"
    else:
        print("Unsupported language detected (only Persian/Arabic supported).")
        await speak("Only Persian and Arabic are supported. Please speak in Persian or Arabic.")
        return

    # Call Ollama to translate
    translation = translate_via_ollama(user_text, src, tgt)
    if not translation:
        await speak("Translation failed.")
        return

    print(f"➡ Translation ({src}→{tgt}): {translation}")
    await speak(translation)

# ------------------------- PRE-RUN SELF-TEST (NO HISTORY) -------------------------
def pre_run_test():
    """
    Quick no-history smoke test to ensure whisper and TTS behave.
    - Generate a short TTS utterance "test" (in English neutral) and ensure it generates audio.
    - Run a quick Whisper transcription on a short synthetic 0.5s silence (non-fatal).
    """
    print("Running pre-run tests (no history)...")
    # TTS smoke test
    try:
        print(" - Testing TTS generate...")
        wav = tts_generate_sync("test")
        if wav is None:
            print(" ‼ TTS generate returned None")
        else:
            print(" ✓ TTS generate OK")
    except Exception as e:
        print(" ‼ TTS generate test failed:", e)

    # Whisper smoke test: transcribe a short silent buffer (should not crash)
    try:
        print(" - Testing Whisper transcribe on 0.5s silence...")
        silence = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        _ = whisper_model.transcribe(silence, fp16=False)
        print(" ✓ Whisper transcribe OK")
    except Exception as e:
        print(" ‼ Whisper transcribe test failed:", e)

    print("Pre-run tests finished.\n")

# ------------------------- MAIN LOOP -------------------------
async def translator_loop():
    print("🎧 Translator running: speak in Persian or Arabic. Press Ctrl+C to exit.")
    collecting = False
    audio_buffer = []
    silence_counter = 0

    while not _stop_event.is_set():
        try:
            chunk = audio_q.get(timeout=0.1).flatten()
        except Exception:
            # queue empty or interrupted
            await asyncio.sleep(0.01)
            continue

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
                    print("🛑 Speech ended. Processing...")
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
    # Setup signals
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Pre-run tests (no conversation history used)
    pre_run_test()

    # Start microphone thread
    mic_thread = threading.Thread(target=record_microphone, kwargs={"blocking": True}, daemon=True)
    mic_thread.start()

    # Run translator loop
    try:
        asyncio.run(translator_loop())
    except KeyboardInterrupt:
        _shutdown()
    except Exception as e:
        print("Unexpected error in main loop:", e)
        _shutdown()

    time.sleep(0.2)
    print("Exited.")
