#!/usr/bin/env python3
"""
Voice Chatbot with Whisper + Chatterbox TTS + Ollama
- VAD + RMS threshold for mic input
- Threaded audio recording
- Async chat loop
"""

import os
import queue
import threading
import asyncio
import requests
import numpy as np
import sounddevice as sd
import webrtcvad
import torch
import whisper
from safetensors.torch import load_file as load_safetensors
from chatterbox_git.src.chatterbox import mtl_tts

# Prepare session with retries
_session = requests.Session()


# ------------------------- CONFIG -------------------------
SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)
SILENCE_MS = 1000
SILENCE_FRAMES = SILENCE_MS // FRAME_MS
VAD_MODE = 3
RMS_THRESHOLD = 0.02  # adjust: higher = less sensitive
OLLAMA_URL = "http://localhost:11434/api/generate"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TTS_RETRY_ATTEMPTS = 2

# ------------------------- AUDIO QUEUE & VAD -------------------------
audio_q = queue.Queue()
vad = webrtcvad.Vad(VAD_MODE)


def audio_callback(indata, frames, time, status):
    if status:
        print("InputStream status:", status)
    audio_q.put(indata.copy())


def record_microphone():
    """Starts the microphone input stream (threaded)"""
    with sd.InputStream(
        channels=CHANNELS,
        samplerate=SAMPLE_RATE,
        dtype="float32",
        blocksize=FRAME_SIZE,
        callback=audio_callback
    ):
        threading.Event().wait()  # keep thread alive


def is_speech(frame):
    """Return True if frame passes VAD and RMS threshold"""
    rms = np.sqrt(np.mean(frame**2))
    if rms < RMS_THRESHOLD:
        return False
    pcm16 = (frame * 32767).astype(np.int16).tobytes()
    return vad.is_speech(pcm16, SAMPLE_RATE)


# ------------------------- LOAD MODELS -------------------------
print("Loading Whisper...")
whisper_model = whisper.load_model("large-v3", device=DEVICE)
print("Whisper ready.")

print("Loading Chatterbox TTS...")
multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
t3_state = load_safetensors("t3_fa.safetensors", device=DEVICE)
multilingual_model.t3.load_state_dict(t3_state)
multilingual_model.t3.to(DEVICE).eval()
print("TTS ready.")

# ------------------------- OLLAMA CHAT -------------------------

def ask_gemma(prompt: str) -> str:
    payload = {
        "model": "gemma3n:e2b",
        "prompt": prompt,
        "system": "Reply in short, clear, conversational answers.",
        "stream": False,
    }
    r = _session.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "")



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
    text = text.strip() or "..."
    async with tts_lock:
        last_exc = None
        for attempt in range(1, TTS_RETRY_ATTEMPTS + 1):
            try:
                wav = await asyncio.to_thread(tts_generate_sync, text)
                audio = wav.squeeze(0)
                audio_np = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
                sd.play(audio_np, samplerate=getattr(multilingual_model, "sr", SAMPLE_RATE))
                sd.wait()
                return
            except Exception as e:
                print(f"⚠ TTS attempt {attempt} failed:", e)
                last_exc = e
                if _disable_alignment_analyzer_safely():
                    print("⚠ Alignment analyzer disabled. Retrying...")
        print("‼ TTS failed after retries. Last error:", last_exc)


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


# ------------------------- RUN -------------------------
if __name__ == "__main__":
    mic_thread = threading.Thread(target=record_microphone, daemon=True)
    mic_thread.start()
    try:
        asyncio.run(chat_loop())
    except KeyboardInterrupt:
        print("\nExiting...")
