"""Lay out an MS-SNSD checkout for train.py: VCTK speech plus speech-free background noise.

Source: https://github.com/microsoft/MS-SNSD at commit SOURCE_COMMIT.
"""

import argparse
import shutil
from pathlib import Path

SOURCE_COMMIT = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
SPEAKERS = 40
# No babble, announcements or neighbour talk. Each split uses different files.
BACKGROUND = {
    "train": (
        "noise_train/Traffic_*.wav",
        "noise_train/Park_*.wav",
        "noise_train/AirConditioner_*.wav",
        "noise_train/VacuumCleaner_*.wav",
        "noise_train/Typing_*.wav",
    ),
    "val": (
        "noise_test/AirConditioner_*.wav",
        "noise_test/VacuumCleaner_*.wav",
        "noise_test/Typing_*.wav",
        "noise_test/CopyMachine_*.wav",
    ),
    "test": ("noise_train/Field_*.wav", "noise_train/Metro_*.wav", "noise_train/Car_*.wav"),
}


def prepare(source: Path, target: Path) -> None:
    """Copy the first 40 speakers by ID into numeric folders, and the noise into splits."""
    clips = sorted((source / "clean_train").glob("p*_*.wav"))
    ids = sorted({p.stem.split("_")[0] for p in clips}, key=lambda s: int(s[1:]))[:SPEAKERS]
    for path in clips:
        speaker = path.stem.split("_")[0]
        if speaker in ids:
            folder = target / "speech" / speaker[1:]
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, folder / path.name)
    for split, patterns in BACKGROUND.items():
        folder = target / "background" / split
        folder.mkdir(parents=True, exist_ok=True)
        for pattern in patterns:
            for path in sorted(source.glob(pattern)):
                shutil.copyfile(path, folder / f"{path.parent.name}_{path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MS-SNSD checkout")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)


if __name__ == "__main__":
    main()
