"""Recovery B validation experiment. Run in a dedicated CPU process."""

import csv
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from . import fetch, train
from . import recovery_data as data
from . import recovery_metrics as metrics
from .recovery_fit import fit, reload_checked, save

SEEDS = (42, 123, 2026)


def stage(folder):
    import subprocess

    with TemporaryDirectory() as tmp:
        # Isolate config in the child, including on failed installation.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import config,sys; from pathlib import Path; config.CACHE=Path(sys.argv[1]); "
                "from prism.voice.fetch import install_style; install_style(Path(sys.argv[2]))",
                tmp,
                str(folder.resolve()),
            ],
            cwd=Path(train.__file__).resolve().parents[2],
            check=True,
        )
        for name in fetch.STYLE_FILES:
            if train._sha256_file(Path(tmp) / "voice" / "style" / name) != train._sha256_file(
                folder / name
            ):
                raise ValueError("Staged bundle differs")


def experiment(rows, raw, out, meta, revision, *, smoke=False):
    import torch

    if not smoke and (meta["archive_sha256"] != data.ARCHIVE_SHA or len(rows) != 560):
        raise ValueError("Expected official development archive")
    if data.development([data.parse(r["member"]) for r in rows]) != rows:
        raise ValueError("Unexpected manifest")
    if any(a != b for a, b in data.balance(rows).values()):
        raise ValueError("Unbalanced decay assignment")
    mask = data.partition(rows)
    pre, x = data.preprocess(rows, raw)
    y = np.array([train.EMOTION_LABELS.index(r["emotion"]) for r in rows])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        meta,
        git_revision=revision,
        seeds=SEEDS,
        smoke=smoke,
        python=sys.version,
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        torch_threads=1,
        device="cpu",
        dependencies={
            k: version(k) for k in ("torch", "scikit-learn", "joblib", "threadpoolctl")
        },
        manifest_sha256=data.digest(rows),
        decays=train.DECAY_SETTINGS,
        selection="earliest maximum dry validation macro-F1",
    )
    save(out / "manifest.json", rows)
    save(out / "balance.json", data.balance(rows))
    save(out / "distributions.json", metrics.distributions(rows, raw))
    records = []
    for seed in SEEDS:
        folder = out / str(seed)
        results = fit(x, y, mask, pre, folder, seed, epochs=2 if smoke else 30)
        save(
            folder / "splits.json",
            {s: [r["uid"] for r in rows if r["split"] == s] for s in ("train", "val")},
        )
        restored = train.FeaturePreprocessor.load(folder / "preprocessor.npz").transform(raw)
        if not np.array_equal(restored, x):
            raise ValueError("Preprocessor round trip failed")
        if seed == 42:
            stage(folder)
        for coefficient, item in results.items():
            cfg = item["config"]
            epoch = cfg["selected_epoch"]
            name = f"style_encoder_lambda{coefficient}"
            model, error = reload_checked(
                folder / f"{name}.pt", folder / f"{name}_validation.npy", restored[~mask]
            )
            scores = metrics.evaluate(model, rows, restored, y)
            selected = cfg["history"][epoch - 1]
            record = {
                "seed": seed,
                "lambda": coefficient,
                "epoch": epoch,
                "max_logit_error": error,
                "train_loss": selected["train_loss"],
                "val_loss": selected["val_loss"],
                **scores,
            }
            save(folder / f"{name}_metrics.json", record)
            records.append(record)
    summary = metrics.summarize(records)
    save(out / "summary.json", summary)
    info["seed42_installer_verified"] = True
    info["training_seconds"] = sum(
        json.loads(p.read_text())["seconds"] for p in out.glob("*/*_config.json")
    )
    save(out / "metadata.json", info)
    for filename, items in [("scores", records), ("changes", summary["changes"])]:
        with (out / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                [k for k, v in items[0].items() if np.isscalar(v)],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(items)
    return records, summary


def plots(out, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    matrix, panels = plt.subplots(6, 2, figsize=(8, 18), layout="constrained")
    for i, r in enumerate(records):
        seed, lam = r["seed"], r["lambda"]
        title = f"Seed {seed}   λ = {lam}"
        cfg = json.loads(
            (out / str(seed) / f"style_encoder_lambda{lam}_config.json").read_text()
        )
        ax = axes.flat[i]
        for key in ("dry_f1", "wet_f1", "train_loss", "val_loss"):
            ax.plot(
                range(1, len(cfg["history"]) + 1), [h[key] for h in cfg["history"]], label=key
            )
        ax.axvline(r["epoch"], color="gray", linestyle=":")
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=7, ncol=2)
        for j, view in enumerate(("dry", "wet")):
            a = panels[i, j]
            counts = np.array(r[view]["confusion"])
            a.imshow(counts, cmap="Blues", vmin=0, vmax=max(1, counts.sum(axis=1).max()))
            a.set(title=f"{title}   {view}", xlabel="Predicted", ylabel="True")
            a.set_xticks(range(4), train.EMOTION_LABELS)
            a.set_yticks(range(4), train.EMOTION_LABELS)
            for (m, n), count in np.ndenumerate(counts):
                a.text(
                    n,
                    m,
                    str(count),
                    ha="center",
                    va="center",
                    color="white" if count > counts.sum(axis=1).max() / 2 else "black",
                )
    for figure, name in [(fig, "curves"), (matrix, "confusion")]:
        figure.savefig(out / f"{name}.png", dpi=140)
        plt.close(figure)
    save(out / "plot_version.json", {"matplotlib": version("matplotlib")})


def export(out):
    files = [
        out / f
        for f in (
            "metadata.json",
            "manifest.json",
            "distributions.json",
            "balance.json",
            "summary.json",
            "changes.csv",
            "scores.csv",
            "curves.png",
            "confusion.png",
            "plot_version.json",
        )
    ]
    for seed in SEEDS:
        folder = out / str(seed)
        files.extend(folder / name for name in (*fetch.STYLE_FILES, "splits.json"))
        files.extend(
            folder / f"style_encoder_lambda{lam}_{ext}"
            for lam in (0.0, 0.1)
            for ext in ("config.json", "metrics.json", "validation.npy")
        )
    save(
        out / "sha256.json",
        {p.relative_to(out).as_posix(): train._sha256_file(p) for p in files},
    )
    archive = out / "PRISM_voice_recovery_v2.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for p in [*files, out / "sha256.json"]:
            z.write(p, p.relative_to(out))
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("Invalid result ZIP")
    return archive
