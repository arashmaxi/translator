from chatterbox_git.src.chatterbox import mtl_tts
import torchaudio as ta
from safetensors.torch import load_file as load_safetensors

device = "cuda" # or mps or cuda

multilingual_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=device)

# ----
# Then download the file from huggingface and place it in the current directory.
# ----


t3_state = load_safetensors("t3_fa.safetensors", device="cpu")
multilingual_model.t3.load_state_dict(t3_state)
multilingual_model.t3.to(device).eval()

persian_text = "روزی در شهری که مردمش بیشتر عمر خود را در کارهای بیهوده تلف می‌کردند، پیرمردی دانا زندگی می‌کرد که او را «حکیم قول‌و‌قِیل» می‌نامیدند؛ چون بیش از آن‌که کاری انجام دهد، حرف می‌زد و توضیح می‌داد. روزی شاگردی جوان نزد او آمد و گفت: «ای حکیم، چرا مردم این شهر با این همه ناله و شکایت، هیچ تلاشی برای بهتر شدن کارها نمی‌کنند؟»"
wav_persian = multilingual_model.generate(persian_text, language_id=None)
ta.save("test-fa.wav", wav_persian, multilingual_model.sr)
