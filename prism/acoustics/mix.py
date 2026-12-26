"""Convolve speech with a room response and add noise at a calibrated SNR."""

import numpy as np
from scipy.signal import fftconvolve

import config

CROSSFADE_S = 0.05


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full convolution (N + L - 1 samples) in float64."""
    x = x.astype(np.float64)
    return x if h.size == 1 and h[0] == 1 else fftconvolve(x, h, mode="full")


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def segment(track: np.ndarray, length: int, seed: int) -> np.ndarray:
    """Deterministic cut of a noise track, looping short tracks with crossfades.

    The seed alone picks the starting point in `track`, so the same seed starts at the
    same place whatever `length` is asked for: switching room presets (which changes the
    wet length) does not change which part of the noise recording gets used.
    """
    rng = np.random.default_rng(seed % 2**64)
    loop = np.roll(track.astype(np.float64), -int(rng.integers(track.size)))
    if length <= loop.size:
        return loop[:length].copy()
    fade = round(CROSSFADE_S * config.SAMPLE_RATE)
    if loop.size < 4 * fade:
        raise ValueError("Noise track is too short to loop")
    ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2  # equal gain: ramp + reverse == 1
    out = loop.copy()
    while out.size < length:
        joined = out[-fade:] * ramp[::-1] + loop[:fade] * ramp
        out = np.concatenate((out[:-fade], joined, loop[fade:]))
    return out[:length]


def add_noise(wet: np.ndarray, noise: np.ndarray, snr_db: float, reference: int) -> np.ndarray:
    """Scale noise so RMS(wet) / RMS(noise) over the first `reference` samples gives snr_db.

    `noise` must be as long as `wet`. No limiting is applied here.
    """
    signal, floor = _rms(wet[:reference]), _rms(noise[:reference])
    if not floor > 1e-6:
        raise ValueError("Noise segment is silent")
    return wet + noise * (signal / (floor * 10 ** (snr_db / 20)))


def limit(y: np.ndarray) -> np.ndarray:
    """Apply one common gain only if needed, then return contiguous float32."""
    peak = np.abs(y).max()
    if peak > 1:
        y = y / peak
    return np.clip(y, -1, 1).astype(np.float32)
