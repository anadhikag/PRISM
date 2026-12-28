"""Explicit, verified ECAPA download or local style bundle installation."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import config as c
import contracts as ct

MODEL = "spkrec-ecapa-voxceleb"
REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
WEIGHT = "embedding_model.ckpt"
SHA256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
STYLE_FILES = (
    "style_encoder_lambda0.0.pt",
    "style_encoder_lambda0.1.pt",
    "preprocessor.npz",
    "label_order.json",
)


def verify(path: Path):
    if not path.is_file():
        raise ct.MissingWeights(f"Missing {path}. Run python -m prism.voice.fetch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"ECAPA SHA-256 mismatch at {path}")


def fetch_ecapa():
    folder = c.model_cache("voice") / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / WEIGHT
    if target.exists():
        try:
            verify(target)
            return target
        except ValueError:
            pass  # Replace only after verifying a complete fresh download.
    url = f"https://huggingface.co/speechbrain/{MODEL}/resolve/{REVISION}/{WEIGHT}"
    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / WEIGHT
        with urlopen(url, timeout=90) as response, staged.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify(staged)
        staged.replace(target)
    return target


def install_style(source: Path):
    """Copy a complete trusted local training output without overwriting a bundle."""
    target = c.model_cache("voice") / "style"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "style"
        staged.mkdir()
        for name in STYLE_FILES:
            shutil.copyfile(source / name, staged / name)
        if target.exists():
            raise FileExistsError(target)
        staged.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style-dir", type=Path, help="Install local training outputs only")
    args = parser.parse_args()
    print(install_style(args.style_dir) if args.style_dir else fetch_ecapa())
