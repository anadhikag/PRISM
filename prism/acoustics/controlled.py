"""Controlled dev-clean replay. Each run builds a fresh, isolated candidate."""

import csv
import hashlib
import io
import json
import platform
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from prism.acoustics import assets, features, mix, model, rir, train

VAL = {3576, 3752, 3853, 5338, 5536, 5694, 5895, 6241}
TEST = {6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842}
GRID = [("quiet", None)] + [(s, d) for s in ("traffic", "forest") for d in (5, 10, 15, 20, 30)]
LABELS = list(model.LABELS.values())


def require(ok):
    if not ok:
        raise ValueError("Controlled fixture integrity check failed")


def noise_seed(split, source):
    return int.from_bytes(
        hashlib.sha256(f"noise-v2/{split}/{source}".encode()).digest()[:8], "big"
    )


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", "utf8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fixtures(x, group, tracks, condition=None):
    """Use one excerpt per take and audit every pre-limit residual."""
    first = group[0]
    scene, snr = condition or (first["noise_id"].split("/")[-1], first["snr_db"])
    if snr:
        noise = mix.segment(tracks[first["split"] + "/" + scene], len(x), first["noise_seed"])
    for r in group:
        wet = (
            x.astype(float)
            if r["room"] == "dry"
            else mix.convolve(
                x, rir.simulate(float(r["t_s"]), int(r["rir_seed"]), float(r["late_gain"]))
            )[: len(x)]
        )
        y = wet
        if snr:
            y = mix.add_noise(wet, noise, float(snr), len(x))
            residual = y - wet
            require(abs(20 * np.log10(mix._rms(wet) / mix._rms(residual)) - float(snr)) < 1e-6)
            require(
                np.allclose(
                    residual / mix._rms(residual), noise / mix._rms(noise), atol=1e-8, rtol=0
                )
            )
        require(len(y) == len(x))
        yield model.LABELS[r["room"]], mix.limit(y)


def prepare(bundle, data):
    require(
        assets.sha256(bundle)
        == "c507ec25aafce6b2a280928250a70fc1c0202492f0a13396e84a2d8a9268797e"
    )
    require(
        assets.sha256(data)
        == "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"
    )
    tracks = {}
    with zipfile.ZipFile(bundle) as z:
        prefix = ".cache/acoustics/"
        rows = list(csv.DictReader(io.StringIO(z.read(prefix + "model/manifest.csv").decode())))
        hashes = json.loads(z.read(prefix + "noise/assets.json"))
        require(len(set(hashes.values())) == len(hashes))
        for key in ("train/traffic", "train/forest", "val/traffic", "val/forest"):
            raw = z.read(prefix + "noise/" + key + ".wav")
            require(hashlib.sha256(raw).hexdigest() == hashes[key])
            tracks[key], rate = sf.read(io.BytesIO(raw))
            require(rate == 16000 and tracks[key].ndim == 1)
    train.check_disjoint(rows)
    require(len({r["rir_seed"] for r in rows}) == 800)
    for split, count in train.SPEAKERS.items():
        speakers = Counter(int(r["speaker"]) for r in rows if r["split"] == split)
        require(len(speakers) == count and set(speakers.values()) == {20})
        if split != "train":
            require(set(speakers) == (VAL if split == "val" else TEST))
    groups = {}
    for r in rows:
        if r["split"] == "test":
            continue
        src = r["source"]
        require(
            int(src.split("/")[0]) == int(r["speaker"]) == int(Path(src).stem.split("-")[0])
            and int(r["speaker"]) not in TEST
        )
        r.update(protocol=2, noise_seed=noise_seed(r["split"], src))
        if r["noise_id"] != "none":
            require(
                r["noise_id"].startswith(r["split"] + "/")
                and hashes[r["noise_id"]] == r["noise_sha256"]
            )
        groups.setdefault(src, []).append(r)
    require(len({g[0]["noise_seed"] for g in groups.values()}) == 160)
    for g in groups.values():
        require([r["room"] for r in g] == list(model.LABELS))
        require(len({(r["noise_id"], r["snr_db"], r["noise_seed"]) for r in g}) == 1)
    audio = {}
    with tarfile.open(data, "r|gz") as tar:
        for m in tar:
            src = m.name.removeprefix("LibriSpeech/dev-clean/")
            if src in groups and m.isfile():
                x, rate = sf.read(io.BytesIO(tar.extractfile(m).read()))
                require(rate == 16000 and x.ndim == 1 and 48000 <= len(x) <= 128000)
                audio[src] = x
    require(audio.keys() == groups.keys())
    return groups, audio, tracks, hashes


def run(bundle, data, root, out):
    import joblib
    import scipy
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    from threadpoolctl import threadpool_limits

    old = model.paths(assets.cache())[0]
    require(
        assets.sha256(old) == "732f32f4aa0e71ca0988f3f0d662658ec7cdafe921cf0e65a721099f1ece2148"
    )
    original = model.load(assets.cache())
    groups, audio, tracks, hashes = prepare(bundle, data)
    weights, card = model.paths(root)
    weights.parent.mkdir(parents=True, exist_ok=False)
    manifest = weights.parent / "manifest.csv"
    table(manifest, [r for g in groups.values() for r in g])
    forest = RandomForestClassifier(
        n_estimators=150, class_weight="balanced", min_samples_leaf=5, random_state=42, n_jobs=1
    )
    info = dict(
        protocol=2,
        archive=assets.sha256(data),
        bundle=assets.sha256(bundle),
        original=assets.sha256(old),
        manifest=assets.sha256(manifest),
        noise=hashes,
        conditions=GRID,
        params=forest.get_params(),
        labels=LABELS,
        window=features.WINDOW,
        hop=features.HOP,
        feature_version=features.VERSION,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        python=platform.python_version(),
        soundfile=sf.__version__,
        joblib=joblib.__version__,
        sources={
            p.name: hashlib.sha256(p.read_text().encode()).hexdigest()
            for p in [
                Path(__file__),
                Path("config.py"),
                *(Path(m.__file__) for m in (features, model, rir, mix, train)),
            ]
        },
    )
    info["protocol_sha256"] = fingerprint(info)
    with threadpool_limits(limits=1):
        X, y = [], []
        for src, g in groups.items():
            if g[0]["split"] == "train":
                for label, clip in fixtures(audio[src], g, tracks):
                    for w in features.windows(clip):
                        X.append(features.extract(w))
                        y.append(label)
        print("verified training windows", len(y), flush=True)
        require(len(y) == 2284)
        forest.fit(np.stack(X), y)
        joblib.dump(forest, weights)
        info.update(train_windows=len(y), sha256=assets.sha256(weights))
        save(card, info)
        model.load.cache_clear()
        candidate = model.load(root)
        predictions = []
        results = {}
        summary = []
        for scene, snr in GRID:
            name = scene + (f" {snr}" if snr else "")
            start = len(predictions)
            for src, g in groups.items():
                if g[0]["split"] != "val":
                    continue
                for label, clip in fixtures(audio[src], g, tracks, (scene, snr)):
                    predictions.append(
                        dict(
                            condition=name,
                            source=Path(src).stem,
                            truth=label,
                            original=model.predict_room(original, clip),
                            corrected=model.predict_room(candidate, clip),
                        )
                    )
            rows = predictions[start:]
            truth = [r["truth"] for r in rows]
            require(Counter(truth) == dict.fromkeys(LABELS, 40))
            result = results[name] = {}
            line = dict(condition=name)
            for key in ("original", "corrected"):
                pred = [r[key] for r in rows]
                cm = confusion_matrix(truth, pred, labels=LABELS)
                p, r = precision_recall_fscore_support(
                    truth, pred, labels=LABELS, zero_division=0
                )[:2]
                f = train.macro_f1(truth, pred)
                acc = float(cm.trace() / len(rows))
                result[key] = dict(
                    confusion=cm.tolist(),
                    precision=p.tolist(),
                    recall=r.tolist(),
                    predicted=Counter(pred),
                    errors=int(len(rows) - cm.trace()),
                    accuracy=acc,
                    macro_f1=f,
                )
                line[key + "_accuracy"] = acc
                line[key + "_f1"] = f
            for k in ("accuracy", "f1"):
                line["delta_" + k] = line["corrected_" + k] - line["original_" + k]
            print(line, flush=True)
            summary.append(line)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "predictions.csv", predictions)
    table(out / "scores.csv", summary)
    save(out / "validation.json", results)
    save(out / "candidate.json", info)
    save(
        root / "freeze.json",
        {p.name: assets.sha256(p) for p in (weights, manifest, card, *out.iterdir())},
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "data", "root", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
