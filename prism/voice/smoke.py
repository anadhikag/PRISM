"""Member 2 • Run real inference on a consented local clip."""

import sys
from pathlib import Path

import numpy as np

import config as c
import contracts as ct


def _load_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(path, always_2d=False)
    if sr != c.SAMPLE_RATE:
        raise ValueError(f"Expected {c.SAMPLE_RATE} Hz, got {sr}")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.ascontiguousarray(x.astype(np.float32))
    if np.abs(x).max() > 0:
        x = x / np.abs(x).max()
    return x


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m prism.voice.smoke <path_to_wav>", file=sys.stderr)
        return 2

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 2

    x = _load_wav(path)

    from prism.voice import api

    # Speaker embedding.
    spk = api.speaker(x)
    vec = spk["vector"]
    print(f"speaker: dim={vec.shape[0]} norm={float(np.linalg.norm(vec.astype(float))):.6f}")

    # Style / prosody.
    sty = api.style(x)
    print(
        f"style: f0_hz={sty['f0_hz']} rms_dbfs={sty['rms_dbfs']:.2f} "
        f"duration_s={sty['duration_s']:.3f} emotion={sty['emotion']} "
        f"track_len={len(sty['pitch_track'])}"
    )

    # Pitch modification +2 semitones.
    y = api.modify(x, semitones=2.0)
    sty2 = api.style(y)
    print(
        f"modify(+2): f0_hz={sty2['f0_hz']} rms_dbfs={sty2['rms_dbfs']:.2f} "
        f"duration_s={sty2['duration_s']:.3f}"
    )

    # Zero semitones bypass.
    y0 = api.modify(x, semitones=0.0)
    print(f"modify(0) bit-identical: {bool(np.array_equal(x, y0))}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
