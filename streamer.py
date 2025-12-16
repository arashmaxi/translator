import asyncio
import torch
from chatterbox_git.src.chatterbox import mtl_tts
from safetensors.torch import load_file as load_safetensors

device = "cuda"   # or mps or cpu

multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=device)

# load weights
t3_state = load_safetensors("t3_fa.safetensors", device="cpu")
multilingual_model.t3.load_state_dict(t3_state)
multilingual_model.t3.to(device).eval()


# --- streamer helper ---
def chunk_text(text, max_chars=120):
    """Break text into smaller parts so each can be synthesized independently."""
    chunks = []
    buf = ""
    for word in text.split():
        if len(buf) + len(word) + 1 > max_chars:
            chunks.append(buf)
            buf = word
        else:
            buf += (" " if buf else "") + word
    if buf:
        chunks.append(buf)
    return chunks


async def generate_chunk(text, model, language_id):
    """Run TTS on one chunk (blocking), but run concurrently using asyncio.to_thread()."""
    wav = await asyncio.to_thread(model.generate, text, language_id)
    return wav


async def tts_stream(text, language_id=None):
    """Async generator that yields streaming audio chunks."""
    chunks = chunk_text(text, max_chars=120)

    tasks = []
    for chunk in chunks:
        tasks.append(asyncio.create_task(generate_chunk(chunk, multilingual_model, language_id)))

    # yield audio as soon as each chunk finishes
    for task in tasks:
        audio = await task
        yield audio.squeeze(0)  # stream raw tensor


# ------------------------------------------------------
# Example: consume stream and play audio live in Python
# ------------------------------------------------------
async def main():
    persian_text = "روزی در شهری که مردمش بیشتر عمر خود را در کارهای بیهوده تلف می‌کردند..."

    async for audio_chunk in tts_stream(persian_text):
        print("Received chunk:", audio_chunk.shape)

        # 👉 Here you can send to websocket, pipe, stream, etc.
        # Example: play audio live using sounddevice
        import sounddevice as sd
        sd.play(audio_chunk.cpu().numpy(), samplerate=multilingual_model.sr)
        sd.wait()


asyncio.run(main())
