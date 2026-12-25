"""Explicit, integrity-checked installation of a pinned CPU model."""

import argparse
import os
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


BASE_REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
BASE_SHA256 = {
    **SHA256,
    "config.json": "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
    "model.bin": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
}
MODELS = ("tiny.en", "base.en")


def selected_model():
    name = os.environ.get("PRISM_ASR_MODEL", "base.en")
    if name not in MODELS:
        raise ValueError("PRISM_ASR_MODEL must be base.en or tiny.en")
    return name


def specification(model):
    if model == "tiny.en":
        return REPO, REVISION, SHA256
    if model == "base.en":
        return "Systran/faster-whisper-base.en", BASE_REVISION, BASE_SHA256
    raise ValueError("Unsupported model")


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == digest


def model_dir() -> Path:
    return config.model_cache("content") / REVISION


def directory_for(model):
    return model_dir() if model == "tiny.en" else model_dir().with_name(specification(model)[1])


def verified_model(model="tiny.en"):
    directory = directory_for(model)
    for name, digest in specification(model)[2].items():
        if not valid(directory / name, digest):
            raise MissingWeights(
                f"Missing or corrupt {model} {name}. Run python -m prism.content.fetch --model {model}"
            )
    return directory


def fetch(model="tiny.en"):
    repo, revision, hashes = specification(model)
    directory = directory_for(model)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        for name, digest in hashes.items():
            dest = directory / name
            if not valid(dest, digest):
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
                part = Path(temp) / name
                with urlopen(url, timeout=120) as response, part.open("wb") as stream:
                    copyfileobj(response, stream)
                if not valid(part, digest):
                    raise RuntimeError(f"SHA-256 mismatch for {name}")
                part.replace(dest)
            print(name, digest)
    print(repo, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    fetch(parser.parse_args().model or selected_model())
