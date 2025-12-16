from fastapi import FastAPI, Form
from fastapi.responses import StreamingResponse
import torch
import torchaudio as ta
from safetensors.torch import load_file as load_safetensors
from chatterbox_git.src.chatterbox import mtl_tts
import io

DEVICE = "cuda"
T3_WEIGHTS = "t3_fa.safetensors"

# Load model once
model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
t3_state = load_safetensors(T3_WEIGHTS, device="cpu")
model.t3.load_state_dict(t3_state)
model.t3.to(DEVICE).eval()
SAMPLE_RATE = model.sr

app = FastAPI()

def tensor_to_wav_stream(tensor: torch.Tensor, sr: int):
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.to(torch.float32).cpu()
    buffer = io.BytesIO()
    ta.save(buffer, tensor, sr, format="wav")
    buffer.seek(0)
    return buffer

# Simple HTML page for testing
@app.get("/")
def home():
    return """
    <html>
    <body>
        <h2>Chatterbox Persian TTS</h2>
        <form method="post" action="/tts">
            <input type="text" name="text" value="سلام چطوری؟" size="50">
            <input type="submit" value="Speak">
        </form>
        <audio id="player" controls></audio>
        <script>
        const form = document.querySelector('form');
        const audio = document.getElementById('player');
        form.onsubmit = async (e) => {
            e.preventDefault();
            const formData = new FormData(form);
            const response = await fetch('/tts', {
                method: 'POST',
                body: formData
            });
            const blob = await response.blob();
            audio.src = URL.createObjectURL(blob);
            audio.play();
        };
        </script>
    </body>
    </html>
    """

@app.post("/tts")
def tts(text: str = Form(...)):
    audio_tensor = model.generate(text, language_id=None)
    buffer = tensor_to_wav_stream(audio_tensor, SAMPLE_RATE)
    return StreamingResponse(buffer, media_type="audio/wav")
