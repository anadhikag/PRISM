"""Convert a WAV upload to a validated source. Analysis takes canonical arrays."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

import config
import contracts as ct


def load_wav(path: str | Path) -> ct.Waveform:
    try:
        # libsndfile can silently shorten a truncated RIFF file to its available data.
        with Path(path).open("rb") as stream:
            header = stream.read(8)
            if header[:4] == b"RIFF" and int.from_bytes(header[4:], "little") + 8 > stream.seek(
                0, 2
            ):
                raise ValueError("Incomplete WAV recording")
        with sf.SoundFile(path) as wav:
            if wav.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("Choose a WAV recording.")
            rate = wav.samplerate
            if rate <= 0:
                raise ValueError("Invalid sample rate")
            if not config.SOURCE_MIN_S * rate <= wav.frames <= config.SOURCE_MAX_S * rate:
                raise ValueError(
                    f"Choose a recording of {config.SOURCE_MIN_S}–{config.SOURCE_MAX_S} seconds."
                )
            # Bound decoding for malformed headers and high channel counts.
            blocks = []
            for block in wav.blocks(blocksize=8192, dtype="float64", always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError("Nonfinite WAV samples")
                blocks.append(block.mean(axis=1))
            if not blocks or sum(map(len, blocks)) != wav.frames:
                raise ValueError("Incomplete WAV recording")
    except (sf.LibsndfileError, OSError) as exc:
        raise ValueError("Cannot read WAV recording.") from exc

    samples = np.concatenate(blocks)
    if rate != config.SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = gcd(rate, config.SAMPLE_RATE)
        samples = resample_poly(samples, config.SAMPLE_RATE // divisor, rate // divisor)
    peak = np.abs(samples).max()
    if peak > 1:
        samples /= peak
    result = np.ascontiguousarray(samples, dtype=np.float32)
    ct.validate_audio(result, source=True)
    return result
