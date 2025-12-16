import librosa
import numpy as np
import soundfile as sf
try:
    import pyrubberband as rb
    USE_RUBBERBAND = True
except:
    USE_RUBBERBAND = False
    print("RubberBand not installed. Using librosa instead.")

# Files
vocal_file = "vocal.wav"
music_file = "background.wav"
output_file = "synced_vocal.wav"

# Load audio
vocal, sr_v = librosa.load(vocal_file, sr=None, mono=True)
music, sr_m = librosa.load(music_file, sr=None, mono=True)

# Resample if needed
if sr_v != sr_m:
    print("Resampling vocal to match music sample rate")
    vocal = librosa.resample(y=vocal, orig_sr=sr_v, target_sr=sr_m)
sr = sr_m

# -------------------------
# Compute onset envelopes
# -------------------------
onset_v = librosa.onset.onset_strength(y=vocal, sr=sr)
onset_m = librosa.onset.onset_strength(y=music, sr=sr)

# Optional: normalize
onset_v /= np.max(onset_v) if np.max(onset_v) > 0 else 1.0
onset_m /= np.max(onset_m) if np.max(onset_m) > 0 else 1.0

# -------------------------
# DTW on onset envelopes
# -------------------------
D, wp = librosa.sequence.dtw(X=onset_v.reshape(1, -1),
                             Y=onset_m.reshape(1, -1),
                             metric='euclidean')

# Extract frame mapping
vocal_frames = wp[:, 0]
music_frames = wp[:, 1]

# Map vocal samples to music samples
vocal_times = librosa.frames_to_time(vocal_frames, sr=sr)
music_times = librosa.frames_to_time(music_frames, sr=sr)

# -------------------------
# Piecewise time-stretch
# -------------------------
# Create a new array for warped vocal
warped_vocal = np.zeros_like(music)

# Map each vocal frame to music frame
for i in range(len(vocal_frames)-1):
    start_v = int(vocal_frames[i] * 512)
    end_v   = int(vocal_frames[i+1] * 512)
    start_m = int(music_frames[i] * 512)
    end_m   = int(music_frames[i+1] * 512)

    # Avoid out-of-bounds
    end_v = min(end_v, len(vocal))
    end_m = min(end_m, len(warped_vocal))

    segment = vocal[start_v:end_v]

    if len(segment) == 0 or (end_m - start_m) <= 0:
        continue

    # Stretch segment to fit target length
    if USE_RUBBERBAND:
        stretched = rb.time_stretch(segment, sr, len(segment)/(end_m-start_m))
    else:
        # Fallback: linear resampling
        stretched = librosa.resample(segment, orig_sr=len(segment), target_sr=end_m-start_m)

    warped_vocal[start_m:end_m] = stretched[:end_m-start_m]

# Save warped vocal
sf.write(output_file, warped_vocal, sr)
print("Saved synced vocal to:", output_file)
