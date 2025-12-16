import os
import librosa
import soundfile as sf

# Folder structure:
# audio-crop/
#   └── to-do/
#         ├── file1.flac
#         ├── file2.mp3
#         ├── file3.m4a
#         └── ...
#
# This script converts ALL supported formats to .wav

TO_DO_DIR = os.path.join("audio-crop", "to-do")

SUPPORTED_EXT = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4",
    ".aac", ".wma", ".alac", ".opus", ".aiff", ".aif"
}

TARGET_SR = 44100  # change if needed


def convert_to_wav(path):
    """Load any audio file using ffmpeg via librosa and save as .wav"""
    filename = os.path.basename(path)
    name, _ = os.path.splitext(filename)
    out_path = os.path.join(os.path.dirname(path), f"{name}.wav")

    print(f"[INFO] Converting: {filename} → {name}.wav")

    # Load audio file
    audio, sr = librosa.load(path, sr=TARGET_SR, mono=False)

    # librosa returns mono as 1D, stereo as 2D — convert to standard shape
    if audio.ndim == 1:
        audio = audio.astype("float32")
    else:
        audio = audio.T.astype("float32")  # (samples, channels)

    # Save as WAV
    sf.write(out_path, audio, TARGET_SR)

    print(f"[OK] Saved WAV: {out_path}")


def batch_convert():
    print("\n=== Audio Converter Started ===\n")
    for root, _, files in os.walk(TO_DO_DIR):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in SUPPORTED_EXT:
                full_path = os.path.join(root, f)
                convert_to_wav(full_path)

    print("\n=== Conversion Complete ===")


if __name__ == "__main__":
    batch_convert()
