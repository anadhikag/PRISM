"""Shared CPU runtime settings. Importing creates no directories."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
REPORTS = ROOT / "reports"
MODULES = ("content", "voice", "acoustics")
SAMPLE_RATE = 16_000
SOURCE_MIN_S, SOURCE_MAX_S, PROCESSED_MAX_S = 1, 10, 20
MIN_RMS_DBFS = -55
VECTOR_SIZE = 192
NORM_TOL = 1e-4
HOP_MS = 10
PITCH_RANGE = (-3.0, 3.0)
SNR_RANGE = (5.0, 30.0)
DEFAULT_SNR = 15.0
DEFAULT_SEED = 42


def model_cache(module: str) -> Path:
    if module not in MODULES:
        raise ValueError("Unknown module")
    return CACHE / module
