"""Fetch pinned assets and verify hashes in the module cache. Nothing runs on import."""

import argparse
import tarfile
import urllib.request
from pathlib import Path

from prism.acoustics import assets, model

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
# Matches the checksum published in torchaudio 2.6.0, torchaudio/datasets/librispeech.py
LIBRISPEECH_SHA256 = "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"


def librispeech(root: Path) -> Path:
    """Download dev-clean (about 340 MB), verify it, then extract."""
    archive = root / "dev-clean.tar.gz"
    root.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(LIBRISPEECH_URL, part)
        part.replace(archive)
    if assets.sha256(archive) != LIBRISPEECH_SHA256:
        archive.unlink()
        raise RuntimeError("dev-clean checksum mismatch. The download was removed.")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    return root / "LibriSpeech/dev-clean"


def status(root: Path) -> list[str]:
    """Return missing inference assets, seeding from the repo's bundled copy first."""
    assets.seed_from_bundle(root)
    missing = []
    try:
        model.load(root)
    except RuntimeError as exc:
        missing.append(str(exc))
    for scene in assets.SCENES:
        try:
            assets.load_noise("render", scene, root)
        except RuntimeError as exc:
            missing.append(str(exc))
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech", action="store_true", help="download training speech")
    parser.add_argument("--noise-dir", type=Path, help="import team noise recordings")
    args = parser.parse_args()
    if args.librispeech:
        print(f"Extracted to {librispeech(assets.cache())}")
    if args.noise_dir:
        for key, digest in assets.import_noise(args.noise_dir).items():
            print(f"{digest}  {key}")
    if not args.librispeech and not args.noise_dir:
        missing = status(assets.cache())
        if missing:
            raise SystemExit("Missing assets:\n" + "\n".join(missing))
        print("Acoustics assets verified.")


if __name__ == "__main__":
    main()
