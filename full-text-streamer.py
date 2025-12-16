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

t3_state = load_safetensors("t3_fa.safetensors", device="cuda")
multilingual_model.t3.load_state_dict(t3_state)
multilingual_model.t3.to(device).eval()


# --------------------------------------------------
# Full text → full audio (no chunks)
# --------------------------------------------------
async def generate_full(text):
    """Generate one single audio clip for the entire text."""
    wav = await asyncio.to_thread(multilingual_model.generate, text, None)
    return wav.squeeze(0)


async def speak(text):
    """Generate & play full audio for the entire text."""
    audio = await generate_full(text)

    import sounddevice as sd
    sd.play(audio.cpu().numpy(), samplerate=multilingual_model.sr)
    sd.wait()

    print("Played full audio:", audio.shape)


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
        await speak(msg)

    print("\n✔ آموزش تمام شد! اکنون آماده دریافت ورودی هستم.\n")

    # --------- INTERACTIVE LOOP -----------  
    while True:
        user_text = input("> ")

        if user_text.strip().lower() == "quit":
            print("Bye!")
            break

        await speak(user_text)


# Run
asyncio.run(main())
