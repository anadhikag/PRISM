"""Fit the blind room classifier on disjoint LibriSpeech dev-clean speakers.

The test speakers are written to the manifest but never rendered or scored here.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import config
from prism.acoustics import assets, features, mix, model, rir

SPEAKERS = {"train": 24, "val": 8, "test": 8}
SEED_BASE = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}
CONDITIONS = ("none", "traffic", "forest")
CLIPS_PER_SPEAKER, CLIP_S = 5, (3.0, 8.0)
FIELDS = (
    "source",
    "speaker",
    "split",
    "room",
    "rir_seed",
    "t_s",
    "late_gain",
    "noise_id",
    "noise_sha256",
    "snr_db",
)


def select(data: Path, clips: int = CLIPS_PER_SPEAKER) -> list[dict]:
    """24/8/8 speakers by numeric ID, up to `clips` 3-8 s clips each by sorted ID."""
    speakers = sorted(
        (p for p in data.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    if len(speakers) != sum(SPEAKERS.values()):
        raise ValueError(f"Expected 40 speaker folders in {data}, found {len(speakers)}")
    takes, ordered = [], iter(speakers)
    for split, count in SPEAKERS.items():
        for _ in range(count):
            folder, chosen = next(ordered), 0
            audio = (p for p in folder.rglob("*") if p.suffix in (".flac", ".wav"))
            for path in sorted(audio, key=lambda p: p.stem):
                if CLIP_S[0] <= sf.info(path).duration <= CLIP_S[1]:
                    takes.append(dict(path=path, speaker=folder.name, split=split))
                    chosen += 1
                    if chosen == clips:
                        break
            if not chosen:
                raise ValueError(f"Speaker {folder.name} has no 3-8 s clip")
    return takes


def background_noise(folder: Path) -> dict[str, list[tuple[str, str]]]:
    """<folder>/{train,val,test}/*.wav as (path, sha256): unlabelled noise for robustness."""
    found = {}
    for split in SPEAKERS:
        files = sorted((folder / split).glob("*.wav"))
        if not files:
            raise ValueError(f"No background recordings in {folder / split}")
        found[split] = [(str(p.resolve()), assets.sha256(p)) for p in files]
    return found


def plan(
    takes: list[dict], data: Path, noise_hashes: dict | None, background: dict | None = None
) -> list[dict]:
    """Four rooms per take. Noise condition and SNR are shared by all four."""
    rows, index = [], dict.fromkeys(SPEAKERS, 0)
    for take in takes:
        split, i = take["split"], index[take["split"]]
        index[split] += 1
        condition = CONDITIONS[i % len(CONDITIONS)] if noise_hashes else "none"
        noise_id, digest = f"{split}/{condition}", ""
        if background:  # one take in three stays clean
            condition = "none" if i % 3 == 0 else "background"
            noise_id, digest = background[split][i % len(background[split])]
        elif condition != "none":
            digest = noise_hashes[noise_id]
        take_rng = np.random.default_rng(SEED_BASE[split] + i)
        snr = float(take_rng.uniform(*config.SNR_RANGE))
        for j, room in enumerate(model.LABELS):
            seed = SEED_BASE[split] + 10 * i + j
            rng = np.random.default_rng(seed)
            noisy = condition != "none"
            rows.append(
                dict(
                    source=take["path"].relative_to(data).as_posix(),
                    speaker=take["speaker"],
                    split=split,
                    room=room,
                    rir_seed=seed,
                    t_s=""
                    if room == "dry"
                    else round(rir.DECAY_S[room] * rng.uniform(0.85, 1.15), 4),
                    late_gain="" if room == "dry" else round(rng.uniform(0.3, 0.6), 4),
                    noise_id=noise_id if noisy else "none",
                    noise_sha256=digest if noisy else "",
                    snr_db=round(snr, 2) if noisy else "",
                )
            )
    check_disjoint(rows)
    return rows


def check_disjoint(rows: list[dict]) -> None:
    for key in ("speaker", "source", "rir_seed", "noise_sha256"):
        seen: dict = {}
        for row in rows:
            if row[key] != "" and seen.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Split overlap in {key}: {row[key]}")


def render_row(row: dict, data: Path, root: Path) -> np.ndarray:
    """Re-create one training clip, cropped to source length."""
    x = assets.read_audio(data / row["source"])
    h = (
        np.ones(1)
        if row["room"] == "dry"
        else rir.simulate(row["t_s"], row["rir_seed"], row["late_gain"])
    )
    y = mix.convolve(x, h)[: x.size]
    if row["noise_id"] != "none":
        if Path(row["noise_id"]).is_absolute():
            track = assets.read_audio(Path(row["noise_id"]))
        else:
            track, _ = assets.load_noise(*row["noise_id"].split("/"), root)
        noise = mix.segment(track, y.size, row["rir_seed"])
        y = mix.add_noise(y, noise, row["snr_db"], y.size)
    return mix.limit(y)


def macro_f1(truth: list[str], guess: list[str]) -> float:
    from sklearn.metrics import f1_score

    labels = list(model.LABELS.values())
    return float(f1_score(truth, guess, labels=labels, average="macro", zero_division=0))


def train(
    data: Path,
    root: Path,
    *,
    use_noise: bool = True,
    real_rir: Path | None = None,
    clips_per_speaker: int = CLIPS_PER_SPEAKER,
    background: Path | None = None,
):
    """Fit, save, reload and validate. Returns the model card."""
    import joblib
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix

    noise_hashes = None
    if use_noise and background is None:
        noise_hashes = {
            f"{s}/{n}": assets.load_noise(s, n, root)[1]
            for s in assets.SPLITS
            for n in assets.SCENES
        }
    extra = background_noise(background) if background else None
    rows = plan(select(data, clips_per_speaker), data, noise_hashes, extra)

    x, y = [], []
    for row in rows:
        if row["split"] != "train":
            continue
        for window in features.windows(render_row(row, data, root)):
            x.append(features.extract(window))
            y.append(model.LABELS[row["room"]])
    forest = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        min_samples_leaf=5,  # limits memorising single windows
        random_state=config.DEFAULT_SEED,
        n_jobs=1,
    )
    forest.fit(np.stack(x), y)

    weights, card = model.paths(root)
    weights.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forest, weights)
    reloaded = joblib.load(weights)

    truth, guess, clips, noisy = [], [], [], []
    for row in rows:
        if row["split"] == "val":
            clip = render_row(row, data, root)
            clips.append((row, clip))
            noisy.append(row["noise_id"] != "none")
            truth.append(model.LABELS[row["room"]])
            guess.append(model.predict_room(reloaded, clip))
    labels = list(model.LABELS.values())
    # Classes are balanced, so the majority baseline predicts the first training label.
    majority = max(labels, key=y.count)

    meta = dict(
        sha256=assets.sha256(weights),
        feature_version=features.VERSION,
        sklearn=sklearn.__version__,
        noise_in_training=use_noise or background is not None,
        data=data.name,
        clips_per_speaker=clips_per_speaker,
        train_windows=len(y),
        val_clips=len(truth),
        val_macro_f1=macro_f1(truth, guess),
        majority_macro_f1=macro_f1(truth, [majority] * len(truth)),
        labels=labels,
        val_confusion=confusion_matrix(truth, guess, labels=labels).tolist(),
    )
    for name, wanted in (("clean", False), ("noisy", True)):
        pick = [i for i, flag in enumerate(noisy) if flag is wanted]
        if pick:
            meta[f"val_macro_f1_{name}"] = macro_f1(
                [truth[i] for i in pick], [guess[i] for i in pick]
            )
    if real_rir is not None:
        meta["real_rir"] = probe_real_rir(reloaded, clips, data, real_rir)

    with open(root / "model" / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    card.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    model.load.cache_clear()
    return meta


def probe_real_rir(forest, clips, data: Path, path: Path) -> dict:
    """Predictions for dry validation takes convolved with one measured RIR (first channel)."""
    h, rate = sf.read(path, dtype="float64", always_2d=True)
    h = h[:, 0]
    if rate != config.SAMPLE_RATE:
        from scipy.signal import resample_poly

        h = resample_poly(h, config.SAMPLE_RATE, rate)
    h = h[int(np.abs(h).argmax()) :]  # drop the propagation delay
    h = h / np.linalg.norm(h)
    counts: dict[str, int] = {}
    for row, _ in clips:
        if row["room"] == "dry":
            x = assets.read_audio(data / row["source"])
            label = model.predict_room(forest, mix.limit(mix.convolve(x, h)[: x.size]))
            counts[label] = counts.get(label, 0) + 1
    return dict(name=path.name, sha256=assets.sha256(path), predicted=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=assets.cache() / "LibriSpeech/dev-clean")
    parser.add_argument("--real-rir", type=Path, help="held-out measured RIR from OpenSLR 28")
    parser.add_argument(
        "--no-noise", action="store_true", help="train without noise and record that limitation"
    )
    parser.add_argument("--clips-per-speaker", type=int, default=CLIPS_PER_SPEAKER)
    parser.add_argument(
        "--background", type=Path, help="unlabelled noise in {train,val,test}/*.wav"
    )
    args = parser.parse_args()
    meta = train(
        args.data,
        assets.cache(),
        use_noise=not args.no_noise,
        real_rir=args.real_rir,
        clips_per_speaker=args.clips_per_speaker,
        background=args.background,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
