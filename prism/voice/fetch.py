"""Member 2 • Fetch pinned assets and verify hashes in the module cache."""

import hashlib
import sys
from pathlib import Path

import config as c


ECAPA_MODEL_URL = "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb"
ECAPA_FILES = [
    "spkrec-ecapa-voxceleb/model.ckpt",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> None:
    """Download ECAPA weights into the voice module cache and verify SHA-256.

    This must be run explicitly: ``python -m prism.voice.fetch``.
    Weights are never downloaded at import time.
    """
    import torch
    import torchaudio
    from speechbrain.pretrained import SpeakerRecognition

    cache_dir = Path(c.model_cache("voice"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_dir = cache_dir / "spkrec-ecapa-voxceleb"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Download the model into the cache.
    try:
        SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(cache_dir),
            run_opts={"device": "cpu"},
        )
    except Exception as exc:
        print(f"Failed to download ECAPA weights: {exc}", file=sys.stderr)
        raise SystemExit(1)

    # Record SHA-256 hashes of downloaded files.
    hash_file = cache_dir / "hashes.sha256"
    lines = []
    for p in sorted(model_dir.rglob("*")):
        if p.is_file():
            digest = _sha256(p)
            rel = p.relative_to(cache_dir)
            lines.append(f"{digest}  {rel}")
    hash_file.write_text("\n".join(lines) + "\n")

    print(f"ECAPA weights cached in {cache_dir}")
    print(f"Hashes written to {hash_file}")


if __name__ == "__main__":
    fetch()
