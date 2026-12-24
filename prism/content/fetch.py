"""Explicit, integrity-checked installation of a pinned CPU model."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import config
from contracts import MissingWeights

REPO = "Systran/faster-whisper-tiny.en"
REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
SHA256 = {
    "config.json": "14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5",
    "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
    "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
    "model.bin": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
}


def valid(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == SHA256[path.name]


def model_dir() -> Path:
    return config.model_cache("content") / REVISION


def verified_model():
    directory = model_dir()
    for name in SHA256:
        if not valid(directory / name):
            raise MissingWeights(
                f"Missing or corrupt {name}. Run python -m prism.content.fetch"
            )
    return directory


def fetch():
    directory = model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        for name, digest in SHA256.items():
            dest = directory / name
            if not valid(dest):
                url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
                part = Path(temp) / name
                with urlopen(url, timeout=120) as response, part.open("wb") as stream:
                    copyfileobj(response, stream)
                if not valid(part):
                    raise RuntimeError(f"SHA-256 mismatch for {name}")
                part.replace(dest)
            print(name, digest)
    print(REPO, REVISION)


if __name__ == "__main__":
    fetch()
