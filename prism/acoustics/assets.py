"""Locations and integrity checks for local, uncommitted acoustics assets."""

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import config
import contracts as ct

SPLITS = ("train", "val", "test")
NOISE_SETS = ("render", *SPLITS)
SCENES = ("traffic", "forest")


BUNDLED = Path(__file__).resolve().parent / "artifacts"


def cache() -> Path:
    return config.model_cache("acoustics")


def seed_from_bundle(root: Path) -> list[str]:
    """Copy the model and noise checked into the repo, the first time a cache is empty.

    Lets a fresh clone, or a hosted Space with no training step, use estimate() and
    render(..., noise=...) right away. A cache that already has a sub-folder is left alone,
    even a partial one, so a real train or fetch run is never overwritten.
    """
    copied = []
    for sub in ("model", "noise"):
        src, dst = BUNDLED / sub, root / sub
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
            copied.append(sub)
    return copied


def sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_audio(path: Path) -> np.ndarray:
    """Decode to mono float64 at the project rate."""
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    x = data.mean(axis=1)
    if rate != config.SAMPLE_RATE:
        x = resample_poly(x, config.SAMPLE_RATE, rate)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"Unusable audio: {path.name}")
    return x


def import_noise(source: Path) -> dict[str, str]:
    """Copy <source>/{render,train,val,test}/{traffic,forest}.wav and record hashes."""
    files = {f"{s}/{n}": source / s / f"{n}.wav" for s in NOISE_SETS for n in SCENES}
    missing = [key for key, path in files.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing noise recordings: {', '.join(missing)}")
    hashes = {key: sha256(path) for key, path in files.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Every split and scene needs a different recording")
    for key, path in files.items():
        if not np.sqrt(np.mean(np.square(read_audio(path)))) > 1e-4:
            raise ValueError(f"Silent noise recording: {key}")
    target = cache() / "noise"
    for key, path in files.items():
        (target / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / f"{key}.wav")
    (target / "assets.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    load_noise.cache_clear()
    return hashes


@lru_cache(maxsize=None)
def load_noise(split: str, scene: str, root: Path) -> tuple[np.ndarray, str]:
    """Return (samples, sha256) after checking the registered hash. `root` keys the cache."""
    folder = root / "noise"
    path = folder / split / f"{scene}.wav"
    if not path.is_file():
        seed_from_bundle(root)
    try:
        expected = json.loads((folder / "assets.json").read_text("utf-8"))[f"{split}/{scene}"]
        if sha256(path) != expected:
            raise ct.MissingWeights(f"Noise hash mismatch for {split}/{scene}. Re-import it.")
    except (FileNotFoundError, KeyError) as exc:
        raise ct.MissingWeights(
            f"No {scene} recording. Run python -m prism.acoustics.fetch --noise-dir DIR"
        ) from exc
    x = read_audio(path)
    x.flags.writeable = False
    return x, expected
