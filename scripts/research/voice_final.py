"""Frozen six-model evaluation. Run as a module from the repository root."""

import io
import json
from zipfile import ZipFile

import numpy as np

from prism.acoustics import api as rooms
from prism.voice import recovery_data as data
from prism.voice import recovery_metrics as metrics
from prism.voice import train
from scripts.research import freeze as f

FROZEN_EXPORT_SHA256 = "492fa806f3c3acf15022939c2cb9961648545a31d9f1cc3a039b06b8f5a15b1e"


def transfer(x, r):
    room = {0.35: "bedroom", 1.8: "cathedral"}[r["decay"]]
    # Use production ingestion's common peak gain only for resampling overshoot.
    peak = np.abs(x).max()
    if peak > 1:
        x = x / peak
    return rooms.render(np.ascontiguousarray(x, dtype=np.float32), room=room, seed=r["seed"])[
        : len(x)
    ]


def features(z, r, folder):
    path = folder / (r["uid"] + ".json")
    if not path.exists():
        x, _ = train._load_audio_mono_16k(io.BytesIO(z.read(r["member"])))
        if np.abs(x).max() > 1:
            f.save(folder.parent / "overshoot" / path.name, True)
        views = list(data.pair(x, r["decay"], r["seed"])) + [transfer(x, r)]
        raw = np.stack([train.extract_style_features(v) for v in views])
        f.require(np.isfinite(raw[:, 4:]).all() and not np.isinf(raw).any())
        f.save(path, [[float(a) if np.isfinite(a) else None for a in view] for view in raw])
    return np.asarray(f.read(path), dtype=np.float32)


def score(bundle, rows, raw, split, seed, lam):
    import torch

    stem = f"{seed}/style_encoder_lambda{lam}"
    model = train._build_style_encoder("cpu")
    model.load_state_dict(
        torch.load(io.BytesIO(bundle.read(stem + ".pt")), map_location="cpu", weights_only=True)
    )
    pre = train.FeaturePreprocessor.load(io.BytesIO(bundle.read(f"{seed}/preprocessor.npz")))
    x = pre.transform(raw)
    y = np.array([train.EMOTION_LABELS.index(r["emotion"]) for r in rows])
    mask = data.partition(rows, split)
    scores = metrics.evaluate(model, rows, x, y, score_split=split)
    if split == "val":
        expected = json.loads(bundle.read(stem + "_metrics.json"))
        saved = np.load(io.BytesIO(bundle.read(stem + "_validation.npy")), allow_pickle=False)
        error = float(np.max(abs(model(torch.from_numpy(x[~mask]))[1].numpy() - saved)))
        print(
            seed,
            lam,
            "logit error",
            error,
            "probe deltas",
            *[scores[k] - expected[k] for k in ("logistic", "forest")],
            flush=True,
        )
        f.require(error <= 1e-5)
        for k in ("logistic", "forest", "dry_f1", "wet_f1", "mse", "euclidean", "dimension_sd"):
            f.require(np.allclose(scores[k], expected[k], rtol=0, atol=1e-5))
    scores["dimension_variance"] = np.square(scores["dimension_sd"]).tolist()
    return {"seed": seed, "lambda": lam, **scores}


def run():
    import sys

    final = f.start("voice")
    sys.path.insert(0, str(f.CACHE / "probe172"))
    import sklearn

    f.require(sklearn.__version__ == "1.7.2")
    import torch

    torch.set_num_threads(1)
    f.require(train._sha256_file(f.EXPORT) == FROZEN_EXPORT_SHA256)
    with ZipFile(f.EXPORT) as bundle:
        dev = json.loads(bundle.read("manifest.json"))
        mask = data.partition(dev)
        meta = data.provenance(f.VOICE)
        f.require(meta["archive_sha256"] == data.ARCHIVE_SHA)
        raw = data.features(f.VOICE, dev, f.CACHE / "dev", meta)
        if not final:
            for seed in (42, 123, 2026):
                for lam in (0.0, 0.1):
                    score(bundle, dev, raw, "val", seed, lam)
            with ZipFile(f.VOICE) as z:
                for r in dev[-2:]:
                    features(z, r, f.CACHE / "transfer-dev")
            f.passed("voice")
            return
        all_rows = data.inspect_archive(f.VOICE)
        f.require(data.development(all_rows) == dev)
        test = [data.assignment(r) for r in all_rows if r["split"] == "test"]
        f.require(len(test) == 112 and len({r["seed"] for r in dev + test}) == 672)
        rows = [r for r in dev if r["split"] == "train"] + test
        with ZipFile(f.VOICE) as z:
            block = np.stack([features(z, r, f.private() / "features") for r in test])
        for name, index in (("native", 1), ("transfer", 2)):
            values = np.concatenate([raw[mask], block[:, [0, index]]])
            results = []
            for seed in (42, 123, 2026):
                for lam in (0.0, 0.1):
                    path = f.private() / name / f"{seed}-{lam}.json"
                    if not path.exists():
                        f.save(path, score(bundle, rows, values, "test", seed, lam))
                    results.append(f.read(path))
            f.save(
                f.OUT / (name + ".json"), dict(records=results, **metrics.summarize(results))
            )
            print(name, "complete", flush=True)
        f.save(
            f.OUT / "voice_split.json",
            [{k: r[k] for k in ("uid", "actor", "split", "seed", "decay")} for r in dev + test],
        )


if __name__ == "__main__":
    run()
