"""Measure local consented WAVs without saving audio or embeddings."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

import config as c
import contracts as ct

from . import api


def read_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    data, rate = sf.read(path, always_2d=True)
    mono = data.mean(axis=1)
    if rate != c.SAMPLE_RATE:
        mono = resample_poly(mono, c.SAMPLE_RATE, rate)
    x = np.ascontiguousarray(mono, dtype=np.float32)
    ct.validate_audio(x, source=True)
    return x


def measure_pitch(x):
    original = api.style(x)
    f0 = original["f0_hz"]
    result = {
        "samples": len(x),
        "f0_hz": f0,
        "rms_dbfs": original["rms_dbfs"],
        "duration_s": original["duration_s"],
        "zero_exact": x.tobytes() == api.modify(x).tobytes(),
    }
    for step in (2, -2):
        y = api.modify(x, semitones=step)
        changed = api.style(y)["f0_hz"]
        shift = 12 * math.log2(changed / f0) if changed and f0 else None
        result[str(step)] = {"samples": len(y), "f0_hz": changed, "shift": shift}
    return result


def measure_speaker(x):
    import psutil

    cold = api._ecapa is None
    start = perf_counter()
    model = api._load_ecapa()
    init = perf_counter() - start
    v = api.speaker(x)["vector"]
    start = perf_counter()
    warm = api.speaker(x)["vector"]
    elapsed = perf_counter() - start
    a, b = v.astype(float), warm.astype(float)
    return {
        "shape": list(v.shape),
        "dtype": str(v.dtype),
        "norm": float(np.linalg.norm(a)),
        "self_cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        "init_s": init if cold else None,
        "warm_s": elapsed,
        "rss_mib": psutil.Process().memory_info().rss / 2**20,
        "reused": model is api._load_ecapa(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, nargs="+")
    args = parser.parse_args()
    for path in args.audio:
        x = read_audio(path)
        x.flags.writeable = False
        print(path.name, json.dumps(measure_pitch(x), allow_nan=False), flush=True)
        try:
            print(json.dumps(measure_speaker(x), allow_nan=False), flush=True)
        except ct.MissingWeights as exc:
            print(exc)


if __name__ == "__main__":
    main()
