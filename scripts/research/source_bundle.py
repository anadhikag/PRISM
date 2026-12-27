"""Make a byte-reproducible, source-only Colab upload from committed Git blobs."""

import hashlib
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def build(revision):
    commit = (
        subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"])
        .decode()
        .strip()
    )
    files = ["config.py", "contracts.py", "prism/__init__.py"]
    files.extend(
        "prism/voice/" + name + ".py"
        for name in (
            "__init__",
            "fetch",
            "prosody",
            "train",
            "recovery",
            "recovery_fit",
            "recovery_data",
            "recovery_metrics",
        )
    )
    path = Path("notebooks") / "PRISM_voice_source.zip"
    with ZipFile(path, "w") as z:
        z.writestr(ZipInfo("REVISION"), commit)
        for name in files:
            z.writestr(
                ZipInfo(name), subprocess.check_output(["git", "show", commit + ":" + name])
            )
    print(commit, hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    build(sys.argv[1])
