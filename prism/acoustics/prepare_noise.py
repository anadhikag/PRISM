"""Build stand-in traffic and forest recordings from ESC-50 (CC BY-NC 3.0).

Source: https://github.com/karolpiczak/ESC-50. Every original Freesound source stays in one split.
These are not team recordings. Use them for noncommercial experiments only.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

import config
from prism.acoustics import assets

SCENE_CATEGORIES = {"traffic": ("engine", "car_horn"), "forest": ("chirping_birds", "crickets")}
SHARES = {"train": 0.5, "val": 0.2, "test": 0.15, "render": 0.15}


def assign(sources: list[str], seed: int = config.DEFAULT_SEED) -> dict[str, str]:
    """Map each source ID to one split."""
    order = np.random.default_rng(seed).permutation(sorted(set(sources)))
    edges = np.round(np.cumsum(list(SHARES.values())) * order.size).astype(int)
    parts = np.split(order, edges[:-1])
    return {str(s): split for split, part in zip(SHARES, parts, strict=True) for s in part}


def prepare(esc50: Path, target: Path) -> None:
    with open(esc50 / "meta/esc50.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for scene, categories in SCENE_CATEGORIES.items():
        chosen = [r for r in rows if r["category"] in categories]
        # Assigned per scene so that no source can land in two splits.
        splits = assign([r["src_file"] for r in chosen])
        for split in SHARES:
            parts = []
            for row in sorted(chosen, key=lambda r: r["filename"]):
                if splits[row["src_file"]] == split:
                    x = assets.read_audio(esc50 / "audio" / row["filename"])
                    rms = np.sqrt(np.mean(np.square(x)))
                    if rms > 1e-4:  # level each clip so one loud horn does not set the SNR
                        x = x * (0.05 / rms)
                        # Drop silent 50 ms frames, or a noise segment could come out empty.
                        frames = x[: x.size // 800 * 800].reshape(-1, 800)
                        loud = np.sqrt(np.mean(np.square(frames), axis=1)) > 0.005
                        parts.append(frames[loud].ravel())
            (target / split).mkdir(parents=True, exist_ok=True)
            track = np.clip(np.concatenate(parts), -1, 1)
            sf.write(target / split / f"{scene}.wav", track, config.SAMPLE_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("esc50", type=Path, help="ESC-50 checkout")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.esc50, args.target)


if __name__ == "__main__":
    main()
