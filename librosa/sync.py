import librosa
import numpy as np
import soundfile as sf

# OPTIONAL: RubberBand
try:
    import pyrubberband as rb
    USE_RUBBERBAND = True
except:
    USE_RUBBERBAND = False
    print("RubberBand not installed. Using librosa instead.")

cfg = {
    "alignment_metric": "euclidean",
    "mfcc_n": 20,
    "stretch_method": "rubberband",
    "output_file": "synced_vocal.wav",
}

music_file = "background.wav"
vocal_file = "vocal.wav"

music, sr = librosa.load(music_file, sr=None)
vocal, sr2 = librosa.load(vocal_file, sr=None)

# --------------------------------------------------
# SAMPLE RATE FIX
# --------------------------------------------------
if sr != sr2:
    print("Sample rates do not match — resampling vocal.")
    vocal = librosa.resample(y=vocal, orig_sr=sr2, target_sr=sr)

# --------------------------------------------------
# MFCC EXTRACTION
# --------------------------------------------------
mfcc_music = librosa.feature.mfcc(y=music, sr=sr, n_mfcc=cfg["mfcc_n"])
mfcc_vocal = librosa.feature.mfcc(y=vocal, sr=sr, n_mfcc=cfg["mfcc_n"])

# --------------------------------------------------
# DTW
# --------------------------------------------------
D, wp = librosa.sequence.dtw(
    X=mfcc_vocal,
    Y=mfcc_music,
    metric=cfg["alignment_metric"]
)

if wp.size == 0:
    raise RuntimeError("DTW failed: no warp path found.")

vocal_frames = wp[:, 0]
music_frames = wp[:, 1]

vocal_times = librosa.frames_to_time(vocal_frames, sr=sr)
music_times = librosa.frames_to_time(music_frames, sr=sr)

# --------------------------------------------------
# SAFE stretch ratio
# --------------------------------------------------
total_vocal_duration = float(vocal_times[-1])
total_music_duration = float(music_times[-1])

if total_music_duration == 0 or np.isnan(total_music_duration):
    print("WARNING: DTW alignment failed. Fallback ratio = 1.0")
    stretch_ratio = 1.0
else:
    stretch_ratio = total_vocal_duration / total_music_duration

if np.isnan(stretch_ratio) or stretch_ratio <= 0:
    print("WARNING: Invalid stretch ratio. Using 1.0")
    stretch_ratio = 1.0

print("Stretch ratio =", stretch_ratio)

# --------------------------------------------------
# TIME-STRETCH
# --------------------------------------------------
rate = 1.0 / stretch_ratio

if cfg["stretch_method"] == "rubberband" and USE_RUBBERBAND:
    synced_vocal = rb.time_stretch(vocal, sr, rate)
else:
    synced_vocal = librosa.effects.time_stretch(y=vocal, rate=rate)

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------
sf.write(cfg["output_file"], synced_vocal, sr)
print("Saved:", cfg["output_file"])
