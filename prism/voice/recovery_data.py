"""Recovery v2. Inspect names first. Only explicit development members reach the decoder."""

import hashlib
import io
import json
import math
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import config

from . import prosody, train

ARCHIVE_SHA = "5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657"
SCHEMA = "world10-v1"
AUG = "gaussian-rms-v2"
ACTORS = {"train": train.TRAIN_ACTORS, "val": train.VAL_ACTORS, "test": train.TEST_ACTORS}


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def parse(member):
    match = re.fullmatch(
        r"Actor_(0[1-9]|1[0-9]|2[0-4])/(03-01-0[1-8]-0[12]-0[12]-0[12]-\1)\.wav", member
    )
    if not match:
        raise ValueError(f"Invalid speech identity {member}")
    actor, uid = match.groups()
    row = train._parse_ravdess_filename(uid)
    code = row["emotion_code"]
    if code == "01" and row["intensity"] != "01":
        raise ValueError("Invalid neutral intensity")
    split = next(k for k, v in ACTORS.items() if actor in v)
    return dict(
        row, member=member, uid=uid, split=split, emotion=train.EMOTION_CODE_TO_LABEL.get(code)
    )


def inspect_archive(path):
    rows = []
    seen = set()
    with ZipFile(path) as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            row = parse(entry.filename)
            if row["uid"] in seen:
                raise ValueError("Duplicate utterance")
            seen.add(row["uid"])
            if row["emotion"]:
                rows.append(row)
    # 28 is the maximum legal set per actor given the validated fields.
    if Counter(r["actor"] for r in rows) != {f"{i:02}": 28 for i in range(1, 25)}:
        raise ValueError("Incomplete actor partition")
    return sorted(rows, key=lambda r: r["member"])


def assignment(row):
    # Randomly orient a balanced 2 x 2 statement/repetition block.
    block = [row[k] for k in ("split", "actor", "emotion_code", "intensity")]
    index = (int(digest(block)[0], 16) + int(row["statement"]) + int(row["repetition"])) % 2
    seed = int(digest([AUG, row["split"], row["uid"]])[:15], 16)
    return dict(row, seed=seed, decay=train.DECAY_SETTINGS[index])


def development(rows):
    manifest = []
    for row in rows:
        if parse(row["member"]) != row:
            raise ValueError("Inconsistent source metadata")
        if row["split"] != "test":
            manifest.append(assignment(row))
    if len({r["seed"] for r in manifest}) != len(manifest):
        raise ValueError("Repeated identity or RIR seed")
    return manifest


def balance(rows):
    table = {}
    for row in rows:
        for field in ("emotion", "actor", "statement", "repetition", "intensity"):
            key = f"{row['split']}/{row['emotion']}/{field}/{row[field]}"
            table.setdefault(key, [0, 0])[train.DECAY_SETTINGS.index(row["decay"])] += 1
    return table


def rir(decay, seed):
    if decay not in train.DECAY_SETTINGS:
        raise ValueError("Unexpected decay")
    h = np.zeros(math.ceil(16000 * decay))
    h[[0, 192, 464]] = [1, 0.28, 0.17]
    t = np.arange(480, len(h)) / 16000
    late = np.random.default_rng(seed).standard_normal(len(t)) * 10 ** (-3 * t / decay)
    h[480:] = late * (0.45 / np.sqrt(late @ late))
    return h / np.linalg.norm(h)


def pair(x, decay, seed):
    from scipy.signal import fftconvolve

    dry = np.asarray(x, dtype=np.float64)
    if dry.ndim != 1 or not dry.size or not np.isfinite(dry).all() or not np.any(dry):
        raise ValueError("Need finite nonsilent mono audio")
    wet = fftconvolve(dry, rir(decay, seed))[: len(dry)]
    wet *= np.sqrt(np.sum(dry**2) / np.sum(wet**2))
    peak = max(1.0, abs(wet).max(), abs(dry).max())
    views = np.stack([dry, wet]) / peak
    if not np.isfinite(views).all():
        raise ValueError("Nonfinite pair")
    return views.astype(np.float32)


def provenance(path):
    return dict(
        archive_sha256=train._sha256_file(path),
        schema=SCHEMA,
        augmentation=AUG,
        dataset_config=digest([ACTORS, train.EMOTION_CODE_TO_LABEL, 16000]),
        augmentation_config=digest(
            [AUG, train.DECAY_SETTINGS, 16000, 192, 464, 480, 0.28, 0.17, 0.45]
        ),
        source={
            Path(m).name: train._sha256_file(m)
            for m in (__file__, train.__file__, prosody.__file__, config.__file__)
        },
        versions={k: version(k) for k in ("numpy", "scipy", "soundfile", "pyworld")},
    )


def features(path, rows, cache, meta):
    """Atomic actor shards. Reject forged split or room metadata before opening a WAV."""
    if any(r != assignment(parse(r["member"])) or r["split"] == "test" for r in rows):
        raise ValueError("Outside development manifest")
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pair")
    if meta != provenance(path):
        raise ValueError("Stale archive or configuration")
    cache.mkdir(exist_ok=True, parents=True)
    result = np.empty((len(rows), 2, 10), np.float32)
    with ZipFile(path) as z:
        for actor in sorted({r["actor"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["actor"] == actor]
            group = [rows[i] for i in idx]
            metadata = json.dumps([meta, group], sort_keys=True)
            shard = cache / f"{actor}-{digest(metadata)}.npz"
            if shard.exists():
                with np.load(shard, allow_pickle=False) as data:
                    if str(data["metadata"]) != metadata:
                        raise ValueError("Cache manifest mismatch")
                    block = data["features"]
                    if hashlib.sha256(block.tobytes()).hexdigest() != str(data["checksum"]):
                        raise ValueError("Cache checksum mismatch")
            else:
                values = []
                for r in group:
                    audio, _ = train._load_audio_mono_16k(io.BytesIO(z.read(r["member"])))
                    views = pair(audio, r["decay"], r["seed"])
                    values.append([train.extract_style_features(x) for x in views])
                block = np.array(values)
                tmp = shard.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    metadata=metadata,
                    features=block,
                    checksum=hashlib.sha256(block.tobytes()).hexdigest(),
                )
                tmp.replace(shard)
            if (
                block.shape != (len(idx), 2, 10)
                or np.isinf(block).any()
                or not np.isfinite(block[:, :, 4:]).all()
            ):
                raise ValueError("Invalid feature shard")
            result[idx] = block
    return result


def partition(rows, score_split="val"):
    if score_split not in ("val", "test"):
        raise ValueError("Invalid scoring split")
    for r in rows:
        if r["split"] not in ("train", score_split) or r["actor"] not in ACTORS[r["split"]]:
            raise ValueError("Invalid actor partition")
    mask = np.array([r["split"] == "train" for r in rows])
    if not mask.any() or mask.all():
        raise ValueError("Both development splits required")
    return mask


def preprocess(rows, raw):
    mask = partition(rows)
    pre = train.FeaturePreprocessor()
    fitting = raw[mask].reshape(-1, 10).astype(float)
    med = np.nanmedian(fitting, axis=0)
    pre.fit(np.where(np.isnan(fitting), med, fitting))
    pre.medians = med
    x = pre.transform(raw)
    if not np.isfinite(x).all() or not np.all(np.isfinite(pre.stds) & (pre.stds > 0)):
        raise ValueError("Invalid training statistics")
    return pre, x


def local_comparison(paths, pre):
    """In memory only. Pass five consented local WAV paths and a frozen preprocessor."""
    if len(paths) != 5:
        raise ValueError("Expected five consented recordings")
    return [
        dict(
            zip(
                pre.feature_names,
                pre.transform(
                    train.extract_style_features(train._load_audio_mono_16k(p)[0])
                ).tolist(),
                strict=True,
            )
        )
        for p in paths
    ]
