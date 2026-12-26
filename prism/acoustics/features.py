"""Gain-invariant room features from waveform samples only."""

import numpy as np
from scipy.fft import dct, rfft

import config

VERSION = 2
WINDOW = 2 * config.SAMPLE_RATE
HOP = config.SAMPLE_RATE
FRAME, STEP, NFFT = 400, 160, 512  # 25 ms frames every 10 ms
MELS = 26
BANDS = ((0, 6), (6, 12), (12, 19), (19, 26))  # mel filter ranges
MODULATION_HZ = ((0.5, 2), (2, 4), (4, 8), (8, 16), (16, 32))
SLOPE_FRAMES = 10  # 100 ms regression span


def windows(x: np.ndarray) -> list[np.ndarray]:
    """Fixed 2 s windows with 1 s hop. Short audio is zero padded, the tail is kept."""
    if x.size <= WINDOW:
        return [np.pad(x, (0, WINDOW - x.size))]
    starts = list(range(0, x.size - WINDOW + 1, HOP))
    if starts[-1] != x.size - WINDOW:
        starts.append(x.size - WINDOW)
    return [x[s : s + WINDOW] for s in starts]


def _mel_bank():
    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    edges = 700 * (10 ** (np.linspace(0, mel(config.SAMPLE_RATE / 2), MELS + 2) / 2595) - 1)
    freqs = np.fft.rfftfreq(NFFT, 1 / config.SAMPLE_RATE)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))


MEL_BANK = _mel_bank()


def _band_decay(mel: np.ndarray, floor: float) -> list[float]:
    """Per-band decay slopes, level range and envelope modulation.

    Noise usually fills only part of the spectrum, so other bands still show the room.
    """
    t = np.arange(SLOPE_FRAMES) * STEP / config.SAMPLE_RATE
    t = t - t.mean()
    hz = np.fft.rfftfreq(NFFT, STEP / config.SAMPLE_RATE)
    total = (hz >= MODULATION_HZ[0][0]) & (hz < MODULATION_HZ[-1][1])
    out: list[float] = []
    for first, last in BANDS:
        db = 10 * np.log10(mel[:, first:last].sum(axis=1) + floor)
        slopes = np.lib.stride_tricks.sliding_window_view(db, SLOPE_FRAMES) @ t / (t @ t)
        low, median, high = np.percentile(db, [10, 50, 90])
        spectrum = np.abs(rfft(db - db.mean(), NFFT)) ** 2
        energy = spectrum[total].sum() + 1e-9
        out += [*np.percentile(slopes, [5, 10, 25, 75, 90]), high - low, median - low]
        out += [spectrum[(hz >= lo) & (hz < hi)].sum() / energy for lo, hi in MODULATION_HZ]
    return out


def extract(window: np.ndarray) -> np.ndarray:
    """Full and per-band decay statistics, spectral flux and MFCC 1-13 means and SDs."""
    window = np.asarray(window, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(window, FRAME)[::STEP] * np.hanning(FRAME)
    magnitude = np.abs(rfft(frames, NFFT, axis=1))
    power = magnitude**2
    energy = power.sum(axis=1)
    floor = max(energy.max() * 1e-8, 1e-20)  # relative, so overall gain has no effect

    db = 10 * np.log10(energy + floor)
    spans = np.lib.stride_tricks.sliding_window_view(db, SLOPE_FRAMES)
    t = np.arange(SLOPE_FRAMES) * STEP / config.SAMPLE_RATE
    t = t - t.mean()
    slopes = spans @ t / (t @ t)  # dB per second
    falling = slopes[slopes < 0]
    decay = np.percentile(falling, [10, 25, 50, 75, 90]) if falling.size else np.zeros(5)

    shape = magnitude / (np.linalg.norm(magnitude, axis=1, keepdims=True) + np.sqrt(floor))
    flux = np.linalg.norm(np.diff(shape, axis=0), axis=1)

    mel = power @ MEL_BANK.T
    mfcc = dct(np.log(mel + floor), type=2, norm="ortho", axis=1)[:, 1:14]
    return np.concatenate(
        (
            decay,
            [falling.size / slopes.size, flux.mean(), flux.std()],
            mfcc.mean(axis=0),
            mfcc.std(axis=0),
            _band_decay(mel, floor),
        )
    ).astype(np.float32)
