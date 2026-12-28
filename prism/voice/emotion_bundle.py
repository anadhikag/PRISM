"""Pinned experimental emotion assets. Select before starting the application."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import config

PIN = "492fa806f3c3acf15022939c2cb9961648545a31d9f1cc3a039b06b8f5a15b1e"
FOLDER = "style-recovery-v2-seed42"
RECOVERY = {
    "style_encoder_lambda0.0.pt": "e6f68b27fee21d65b4659f4ee3b6dc9d03aa5aa69c0300c6780092ae0a0f2602",
    "style_encoder_lambda0.1.pt": "eed28c33ea1a472cc487c2beb9f7b17ee3b2b9deab9858543565f6167fee6f8c",
    "preprocessor.npz": "a6e19557e20e5acad3804ced5712b94b561b1053ec7211f7d9c2e364d7177471",
    "label_order.json": "e45bdc4daebb239932aa6ad75b9ba9e2f4d41e248c3f16fa0ed40034803cb6bb",
}
HISTORICAL = {
    "style_encoder_lambda0.1.pt": "0652d14a398fe3761d46a112f5331166ad2b69402b10261756dffd51a785e66c",
    "preprocessor.npz": "5b0508ee07572697efa01982dfa763e1f01c9eaa91f57f883ecf741630aa2204",
    "label_order.json": "d621dcb68a698a00948d75469e8558ec03d1f8b8688345d5996a0f85593121d8",
}


def selection():
    choice = os.getenv("PRISM_STYLE", "recovery-v2")
    if choice == "historical":
        return config.model_cache("voice") / "style", 0.1, HISTORICAL
    if choice in ("recovery-v2", "recovery-v2-paired"):
        return (
            config.model_cache("voice") / FOLDER,
            0.0 if choice == "recovery-v2" else 0.1,
            RECOVERY,
        )
    raise ValueError("Unknown PRISM_STYLE")


def metadata():
    _, lam, pins = selection()
    name = f"style_encoder_lambda{lam}.pt"
    return {
        "checkpoint": name,
        "sha256": pins[name],
        "lambda": lam,
        "seed": 42,
        "revision": "recovery-v2" if pins is RECOVERY else "historical",
    }


def verified(raw, pin):
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Emotion asset SHA-256 mismatch")
    return raw


def install(path):
    target = config.model_cache("voice") / FOLDER
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with (
        TemporaryDirectory(dir=target.parent) as tmp,
        ZipFile(io.BytesIO(verified(path.read_bytes(), PIN))) as z,
    ):
        stage = Path(tmp) / FOLDER
        stage.mkdir()
        for name, pin in RECOVERY.items():
            (stage / name).write_bytes(verified(z.read("42/" + name), pin))
        (stage / "integrity.json").write_text(
            json.dumps(
                dict(archive=PIN, seed=42, revision="recovery-v2", files=RECOVERY), indent=2
            ),
            "utf8",
        )
        stage.rename(target)
    return target


if __name__ == "__main__":
    import sys

    print(install(Path(sys.argv[1])))
