"""Member 2 • WORLD analysis and pitch editing on float64 samples."""

import numpy as np

import config as c


def pitch(x64: np.ndarray):
    import pyworld

    # DIO needs several frames to establish voicing on a processed fragment.
    if len(x64) < c.SAMPLE_RATE * c.HOP_MS // 1000:
        return np.zeros(1), np.zeros(1)
    f0, t = pyworld.dio(x64, fs=c.SAMPLE_RATE, frame_period=c.HOP_MS)
    return pyworld.stonemask(x64, f0, t, fs=c.SAMPLE_RATE), t


def modify_pitch(x64: np.ndarray, semitones: float) -> np.ndarray:
    """Resynthesize voiced edits only, retaining the original sample count."""
    import pyworld

    f0, t = pitch(x64)
    voiced = f0 > 0
    if not voiced.any():
        return x64.copy()
    sp = pyworld.cheaptrick(x64, f0, t, fs=c.SAMPLE_RATE)
    ap = pyworld.d4c(x64, f0, t, fs=c.SAMPLE_RATE)
    f0[voiced] *= 2.0 ** (semitones / 12.0)
    y = pyworld.synthesize(f0, sp, ap, fs=c.SAMPLE_RATE, frame_period=c.HOP_MS)
    n = len(x64)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n]
