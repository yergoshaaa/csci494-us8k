"""Audio front end shared by build_cache.py, augment.py, svm_baseline.py and the report.

Keep these three functions unchanged: every cached array depends on them.
"""
import numpy as np
import librosa

SR = 22050
N = SR * 4  # 88,200 samples = 4 s


def load(path):
    """Load a clip as mono float32 at 22,050 Hz (librosa resamples and mixes down)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def fix_4s(y):
    """Center-crop long clips, center-pad short ones with silence, to exactly N samples."""
    if len(y) >= N:
        s = (len(y) - N) // 2
        return y[s:s + N]
    pad = N - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def logmel(y):
    """Log-mel spectrogram -> float16 array of shape (64, 173)."""
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024,
                                       hop_length=512, n_mels=64)
    return librosa.power_to_db(S, ref=np.max).astype(np.float16)
