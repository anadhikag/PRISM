"""Synthetic test-only stand-ins. Never use these in the app."""

import numpy as np

import config as c
import contracts as ct
from pipeline import Modules

DISCONNECTED = Modules(None, None, None, None, None, None)


def transcribe(x: ct.Waveform) -> ct.Transcript:
    ct.validate_audio(x)
    return {"text": "test fixture"}


def speaker(x: ct.Waveform) -> ct.Speaker:
    ct.validate_audio(x)
    return {"vector": np.eye(1, c.VECTOR_SIZE, dtype=np.float32)[0]}


def style(x: ct.Waveform) -> ct.Style:
    ct.validate_audio(x)
    duration = len(x) / c.SAMPLE_RATE
    return dict(
        f0_hz=None,
        rms_dbfs=-20.0,
        duration_s=duration,
        pitch_track=[None] * round(duration * 1000 / c.HOP_MS),
        emotion=None,
    )


def estimate(x: ct.Waveform) -> ct.Estimate:
    ct.validate_audio(x)
    return dict(room=None, scene=None, snr_db=None, rt60_s=None)


def modify(x: ct.Waveform, *, semitones: float = 0.0) -> ct.Waveform:
    ct.validate_audio(x)
    ct.validate_pitch(semitones)
    return x.copy()


def render(
    x: ct.Waveform,
    *,
    room: ct.Room = "dry",
    noise: ct.Noise = "none",
    snr_db: float = c.DEFAULT_SNR,
    seed: int = c.DEFAULT_SEED,
) -> ct.Waveform:
    ct.validate_audio(x)
    ct.validate_render(room, noise, snr_db, seed)
    return x.copy()
