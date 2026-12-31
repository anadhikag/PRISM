"""Stage a reviewed local cache into a fresh checkout, without network access."""

import argparse
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
STYLE = "voice/style-recovery-v2-seed42/"
FILES = (
    "acoustics/model/model.json",
    "acoustics/model/room_rf.joblib",
    "acoustics/noise/assets.json",
    "acoustics/noise/render/traffic.wav",
    "acoustics/noise/render/forest.wav",
    "voice/spkrec-ecapa-voxceleb/embedding_model.ckpt",
    STYLE + "label_order.json",
    STYLE + "preprocessor.npz",
    STYLE + "style_encoder_lambda0.0.pt",
)


def pins():
    freeze = json.loads((ROOT / "reports/release/phase2c/freeze.json").read_bytes())
    prefix = "content/3d3d5dee26484f91867d81cb899cfcf72b96be6c/"
    required = {name: freeze["cache"][name] for name in FILES}
    for name in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin"):
        required[prefix + name] = freeze["asr_files"][name]
    paired = STYLE + "style_encoder_lambda0.1.pt"
    companions = {
        paired: freeze["cache"][paired],
        STYLE
        + "integrity.json": "490f45f7224d1214218b678a895cffee27208e3c12939e93481bdf785780eabf",
    }
    return required, companions


def verify(root, required, optional=None):
    allowed = required | (optional or {})
    directories = {p.as_posix() for name in allowed for p in Path(name).parents}
    sizes = {}

    def visit(path):
        name = path.relative_to(root).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Linked entry: {name}")
        if stat.S_ISDIR(info.st_mode) and name in directories:
            for child in path.iterdir():
                visit(child)
            return
        if name not in allowed or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Unexpected entry: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != allowed[name]:
                raise ValueError(f"SHA-256 mismatch: {name}")
        sizes[name] = info.st_size

    visit(root)
    missing = required.keys() - sizes.keys()
    if missing:
        raise ValueError(f"Missing: {sorted(missing)}")
    return sizes


def stage(source, target, required, companions):
    if os.path.lexists(target):
        raise FileExistsError(target)
    verify(source, required, companions)
    with TemporaryDirectory(dir=target.parent, prefix=".cache-", suffix=".tmp_cache") as tmp:
        pending = Path(tmp) / "runtime"
        for name in required:
            (pending / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, pending / name)
        sizes = verify(pending, required)
        pending.rename(target)
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    target = ROOT / ".cache"
    required, companions = pins()
    sizes = (
        verify(target, required)
        if args.verify
        else stage(args.source, target, required, companions)
    )
    for name in sorted(sizes):
        print(required[name], sizes[name], name)
    print(len(sizes), "files,", sum(sizes.values()), "bytes")


if __name__ == "__main__":
    main()
