"""Benchmark real local speech without persisting recordings or transcripts."""

import argparse
import os
from statistics import median
from time import perf_counter

import config
from prism.content.api import get_model, transcribe
from prism.content.audio import load_wav
from prism.content.fetch import REPO, REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", default=os.getenv("PRISM_AUDIO"))
    path = parser.parse_args().audio or input("Consented WAV path: ").strip().strip('"')
    x = load_wav(path)
    duration = len(x) / config.SAMPLE_RATE
    print(REPO, REVISION)
    print(f"{duration:.5f} s, {config.SAMPLE_RATE} Hz, {x.shape}, {x.dtype}")
    start = perf_counter()
    model = get_model()
    print(f"Initialization including checks and imports: {perf_counter() - start:.4f} s")
    timings = []
    for i in range(6):
        start = perf_counter()
        result = transcribe(x)
        elapsed = perf_counter() - start
        if get_model() is not model:
            raise RuntimeError("Model changed during benchmark")
        if i == 0:
            print("Transcript:", repr(result["text"]))
            print(f"First: {elapsed:.4f} s, RTF {elapsed / duration:.4f}")
        else:
            timings.append(elapsed)
    warm = median(timings)
    print("Warm seconds:", [round(t, 4) for t in timings])
    print(f"Median {warm:.4f} s, RTF {warm / duration:.4f}. Model reused.")
    import psutil

    print(f"Sampled RSS after inference: {psutil.Process().memory_info().rss / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
