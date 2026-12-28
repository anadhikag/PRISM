"""Record the approved protocol and require a committed development pass."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from prism.acoustics import assets
from prism.acoustics import controlled as c
from prism.content import api, fetch
from prism.voice import emotion_bundle as b
from prism.voice import recovery_data as data
from prism.voice import train

CACHE = Path(".cache/phase2c")
OUT = Path("reports/release/phase2c")
LOCK = OUT / "freeze.json"
OLD = Path(".cache/acoustics")
NEW = Path(".cache/room-controlled-v2")
VOICE = Path("../prism-data/Audio_Speech_Actors_01-24.zip")
SPEECH = Path("../prism-data/dev-clean.tar.gz")
ROOM = Path("../prism-artifacts/joel-room-model-current.zip")
EXPORT = Path("../prism-artifacts/voice-recovery-v2/PRISM_voice_recovery_v2.zip")
BASE = "b2f05ecf826fed0539b6e0b19ed7b27e6da677e6"


def require(ok):
    if not ok:
        raise ValueError("Frozen protocol check failed")


def read(path):
    return json.loads(path.read_text("utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    tmp.replace(path)


def private():
    return CACHE / assets.sha256(LOCK)


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def record():
    provenance = read(Path("reports/voice/recovery_c/provenance.json"))
    room = read(Path("reports/acoustics/controlled_v2/candidate.json"))
    require(api.metadata()["model"] == "base.en" and b.selection()[1] == 0)
    fetch.verified_model("base.en")
    files = {}
    for line in Path("scripts/release/assets.sha256").read_text().splitlines():
        pin, key = line.split()
        files[key] = pin
    for name, pin in b.RECOVERY.items():
        files["voice/" + b.FOLDER + "/" + name] = pin
        require(pin == provenance["sha256"]["42/" + name])
    files["room-controlled-v2/model/room_rf.joblib"] = room["sha256"]
    files["room-controlled-v2/model/manifest.csv"] = room["manifest"]
    require(read(NEW / "model/model.json") == room)
    for key, pin in files.items():
        require(assets.sha256(Path(".cache") / key) == pin)
    require(room["original"] == files["acoustics/model/room_rf.joblib"])
    require(assets.sha256(ROOM) == room["bundle"] and assets.sha256(SPEECH) == room["archive"])
    require(
        assets.sha256(VOICE) == data.ARCHIVE_SHA == provenance["metadata"]["archive_sha256"]
    )
    require(assets.sha256(EXPORT) == b.PIN == provenance["zip_sha256"])
    with ZipFile(EXPORT) as z:
        hashes = json.loads(z.read("sha256.json"))
        require(hashes == provenance["sha256"] and len(hashes) == 43)
        for name, pin in hashes.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == pin)
        require(
            json.loads(z.read("42/style_encoder_lambda0.0_config.json"))["selected_epoch"] == 26
        )
    code = [
        Path("config.py"),
        Path("contracts.py"),
        *Path("prism").rglob("*.py"),
        *Path("scripts/research").glob("*.py"),
    ]
    return dict(
        base=BASE,
        source={
            p.as_posix(): hashlib.sha256(p.read_text("utf8").encode()).hexdigest()
            for p in sorted(code)
        },
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "soundfile",
                "pyworld",
                "torch",
                "scikit-learn",
                "speechbrain",
                "faster-whisper",
                "ctranslate2",
                "jiwer",
                "joblib",
            )
        },
        asr=api.metadata(),
        asr_files=fetch.BASE_SHA256,
        cache=files,
        style=dict(b.metadata(), epoch=26),
        voice=dict(
            probe_sklearn="1.7.2",
            dataset=data.ARCHIVE_SHA,
            export=b.PIN,
            files=hashes,
            labels=train.EMOTION_LABELS,
            actors=data.ACTORS,
            preprocessing="world10-v1 frozen train-only",
            native=data.AUG,
            transfer="same native dry and training views, production bedroom for 0.35, cathedral for 1.8, same take seed, no noise, full render cropped to N, no RMS rematch",
            probes="train both native views actors 01-16 only, standardized logistic 2000 iterations and balanced 300 trees depth 4, seed 42, BA. Identical fits for transfer",
            metrics="dry and wet four-class macro-F1, MSE, mean L2, pooled population variance, SD below 1e-5, matched deltas, sample SD, flag wet delta below -0.02",
        ),
        room=dict(
            dataset=room["archive"],
            bundle=room["bundle"],
            protocol=room["protocol_sha256"],
            noise=room["noise"],
            speakers=sorted(c.TEST),
            labels=c.LABELS,
            conditions=c.GRID,
            selection="original manifest five sorted eligible takes per speaker",
            primary="production render with manifest RIR seeds, no noise or pitch, full tails, analyze N",
            secondary="controlled v2 manifest RIR variation and noise-v2/test/source, first N",
            metrics="dataset WER en-nfc-words-v1 summed edits, median dry ECAPA cosine, median absolute 12 log2 F0 ratio, valid counts, accuracy and four-label macro-F1",
        ),
    )


def start(stage):
    require(stage in ("voice", "speech"))
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["development", "final"])
    final = parser.parse_args().mode == "final"
    require(json.loads(json.dumps(record())) == read(LOCK))
    if final:
        require(git("show", "HEAD:" + LOCK.as_posix()) == LOCK.read_text().strip())
        require(
            not git(
                "status",
                "--porcelain",
                "--",
                "scripts/research",
                "prism",
                "config.py",
                "contracts.py",
                str(LOCK),
            )
        )
        for name in ("voice", "speech"):
            require(read(private() / (name + ".pass")) == assets.sha256(LOCK))
    return final


def passed(stage):
    save(private() / (stage + ".pass"), assets.sha256(LOCK))


if __name__ == "__main__":
    require(git("rev-parse", "HEAD") == BASE and not LOCK.exists())
    save(LOCK, record())
