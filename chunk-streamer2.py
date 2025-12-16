import os
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import asyncio
import torch
from chatterbox_git.src.chatterbox import mtl_tts
from safetensors.torch import load_file as load_safetensors

device = "cuda"

# --------------------------------------------------
# Load model
# --------------------------------------------------
multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=device)

t3_state = load_safetensors("t3_fa.safetensors", device="cpu")
multilingual_model.t3.load_state_dict(t3_state)
multilingual_model.t3.to(device).eval()


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def chunk_text(text, max_chars=80):
    chunks, buf = [], ""
    for word in text.split():
        if len(buf) + len(word) + 1 > max_chars:
            chunks.append(buf)
            buf = word
        else:
            buf += (" " if buf else "") + word
    if buf:
        chunks.append(buf)
    return chunks


async def generate_chunk(text):
    wav = await asyncio.to_thread(multilingual_model.generate, text, None)
    return wav.squeeze(0)


async def stream_text(text):
    """Generate & play audio for one full text (tutorial or user input)."""
    chunks = chunk_text(text)

    for ch in chunks:
        audio = await generate_chunk(ch)

        import sounddevice as sd
        sd.play(audio.cpu().numpy(), samplerate=multilingual_model.sr)
        sd.wait()

        print("Streaming:", audio.shape)


# --------------------------------------------------
# Main
# --------------------------------------------------
async def main():

    # --------------- PLAY TUTORIAL FIRST --------------
    tutorial_messages = [
        "به برنامه ما خوش آمدید. اکنون یک آموزش کوتاه ارائه می‌دهم.",
        "برای استفاده کافیست متن خود را تایپ کرده و من آن را برایتان می‌خوانم.",
        "برای خروج از برنامه، تایپ کنید: کوییت یا quit."
    ]

    print("\n▶ Playing tutorial...\n")

    for msg in tutorial_messages:
        await stream_text(msg)

    print("\n✔ آموزش تمام شد! اکنون آماده دریافت ورودی هستم.\n")

    # --------- INTERACTIVE LOOP -----------
    while True:
        user_text = input("> ")

        if user_text.strip().lower() == "quit":
            print("Bye!")
            break

        await stream_text(user_text)


# Run
asyncio.run(main())
