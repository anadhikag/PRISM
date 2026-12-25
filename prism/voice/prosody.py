"""Member 2 • Extract WORLD pitch frames and resynthesize pitch edits."""

import numpy as np


def analyze(x: np.ndarray) -> dict:
    """Analyze audio with WORLD: pitch, spectral envelope, aperiodicity.

    Parameters
    ----------
    x : np.ndarray
        Contiguous mono float64 audio at 16 kHz.

    Returns
    -------
    dict
        Keys: "f0" (ndarray float64), "sp" (spectral envelope),
        "ap" (aperiodicity), "frame_period" (float ms).
    """
    import pyworld

    x64 = np.ascontiguousarray(x, dtype=np.float64)
    frame_period = 10.0  # ms

    f0, t = pyworld.dio(x64, fs=16000, frame_period=frame_period)
    f0 = pyworld.stonemask(x64, f0, t, fs=16000)
    sp = pyworld.cheaptrick(x64, f0, t, fs=16000)
    ap = pyworld.d4c(x64, f0, t, fs=16000)

    return {
        "f0": f0,
        "sp": sp,
        "ap": ap,
        "frame_period": frame_period,
    }


def synthesize(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray) -> np.ndarray:
    """Resynthesize audio from WORLD parameters.

    Parameters
    ----------
    f0, sp, ap : np.ndarray
        WORLD parameters from :func:`analyze`.

    Returns
    -------
    np.ndarray
        Resynthesized float64 audio.
    """
    import pyworld

    return pyworld.synthesize(
        f0, sp, ap, fs=16000, frame_period=10.0
    ).astype(np.float64)


def modify_pitch(x: np.ndarray, semitones: float) -> np.ndarray:
    """Shift voiced pitch by semitones using WORLD resynthesis.

    Parameters
    ----------
    x : np.ndarray
        Contiguous mono float64 audio at 16 kHz.
    semitones : float
        Pitch shift in semitones, range [-3, 3].

    Returns
    -------
    np.ndarray
        Resynthesized float64 audio of the same length as x.
    """
    import pyworld

    x64 = np.ascontiguousarray(x, dtype=np.float64)
    n = x64.shape[0]
    frame_period = 10.0

    f0, t = pyworld.dio(x64, fs=16000, frame_period=frame_period)
    f0 = pyworld.stonemask(x64, f0, t, fs=16000)
    sp = pyworld.cheaptrick(x64, f0, t, fs=16000)
    ap = pyworld.d4c(x64, f0, t, fs=16000)

    # Only modify voiced F0; preserve unvoiced frames (f0 == 0).
    voiced = f0 > 0
    f0_new = f0.copy()
    if np.any(voiced):
        f0_new[voiced] = f0[voiced] * (2.0 ** (semitones / 12.0))

    y = pyworld.synthesize(f0_new, sp, ap, fs=16000, frame_period=frame_period)

    # Trim or pad to original length.
    if y.shape[0] > n:
        y = y[:n]
    elif y.shape[0] < n:
        y = np.pad(y, (0, n - y.shape[0]), mode="constant")

    return y.astype(np.float64)
