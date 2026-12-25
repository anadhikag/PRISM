"""Seeded impulse responses for simulated rooms. These are not measurements of real spaces."""

import math

import numpy as np

import config

DECAY_S = {"bedroom": 0.35, "hall": 0.9, "cathedral": 2.4}
EARLY_TAPS = ((0.012, 0.28), (0.029, 0.17))  # (seconds, gain)
LATE_START_S = 0.030
LATE_GAIN = 0.45


def simulate(decay_s: float, seed: int, late_gain: float = LATE_GAIN) -> np.ndarray:
    """Return a float64 RIR of ceil(rate * decay_s) samples with unit L2 norm.

    The late tail has amplitude 10^(-3t/decay_s), so it is 60 dB down at decay_s.
    late_gain is its L2 norm relative to the unit direct impulse, before normalisation.
    """
    rate = config.SAMPLE_RATE
    h = np.zeros(math.ceil(rate * decay_s))
    h[0] = 1.0
    for seconds, gain in EARLY_TAPS:
        h[round(seconds * rate)] = gain
    start = round(LATE_START_S * rate)
    t = np.arange(start, h.size) / rate
    # default_rng rejects negative seeds. Map any Python integer to a valid one.
    rng = np.random.default_rng(seed % 2**64)
    late = rng.standard_normal(t.size) * 10.0 ** (-3.0 * t / decay_s)
    h[start:] = late * (late_gain / np.linalg.norm(late))
    return h / np.linalg.norm(h)


def room_ir(room: str, seed: int) -> np.ndarray:
    """RIR for a preset. Dry is the identity."""
    return np.ones(1) if room == "dry" else simulate(DECAY_S[room], seed)
