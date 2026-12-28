"""Verify the pinned Colab run without training or opening reserved audio."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prism.voice import recovery_data as data
from prism.voice import recovery_metrics as metrics
from prism.voice import train
from prism.voice.recovery_fit import save, state_hash

PIN = "492fa806f3c3acf15022939c2cb9961648545a31d9f1cc3a039b06b8f5a15b1e"


def check(value):
    if not value:
        raise ValueError("Recovery C evidence mismatch")


def verify(path, dataset, out, cache):
    import torch

    torch.set_num_threads(1)
    check(train._sha256_file(path) == PIN)
    with ZipFile(path) as z:
        check(len(z.namelist()) == len(set(z.namelist())) == 44 and z.testzip() is None)

        def read(name):
            return json.loads(z.read(name))

        hashes = read("sha256.json")
        check(set(hashes) == set(z.namelist()) - {"sha256.json"})
        for name, h in hashes.items():
            check(hashlib.sha256(z.read(name)).hexdigest() == h)
        meta = read("metadata.json")
        rows = read("manifest.json")
        check(meta["archive_sha256"] == data.ARCHIVE_SHA == train._sha256_file(dataset))
        check(data.digest(rows) == meta["manifest_sha256"])
        check(data.development([data.parse(r["member"]) for r in rows]) == rows)
        mask = data.partition(rows)
        check(len(rows) == 560 and sum(mask) == 448 and len({r["seed"] for r in rows}) == 560)
        splits = {s: [r["uid"] for r in rows if r["split"] == s] for s in ("train", "val")}
        val = [r for r in rows if r["split"] == "val"]
        y = np.array([train.EMOTION_LABELS.index(r["emotion"]) for r in val])
        print("verified archive, hashes and partitions", flush=True)
        raw = data.features(dataset, val, cache, data.provenance(dataset))
        configs = []
        results = []
        for seed in (42, 123, 2026):
            check(read(f"{seed}/splits.json") == splits)
            check(read(f"{seed}/label_order.json") == train.EMOTION_LABELS)
            pre = train.FeaturePreprocessor.load(io.BytesIO(z.read(f"{seed}/preprocessor.npz")))
            tx = torch.from_numpy(pre.transform(raw))
            train._set_seed(seed)
            net = train._build_style_encoder("cpu")
            native = state_hash(net)
            # Reproduce the Colab single-rounding uniform transform bit for bit.
            # Preserve and report native Windows differences separately.
            torch.manual_seed(seed)
            with torch.no_grad():
                for param in net.parameters():
                    if param.ndim == 2:
                        bound = float(np.float32(1 / np.sqrt(param.shape[1])))
                    param.copy_(torch.rand(param.shape).double() * (2 * bound) - bound)
            initial = state_hash(net)
            print("native", native, "Colab replay", initial, flush=True)
            loader = torch.utils.data.DataLoader(
                np.flatnonzero(mask).tolist(),
                batch_size=32,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            orders = [
                hashlib.sha256(
                    b"".join(idx.numpy().astype("<i8").tobytes() for idx in loader)
                ).hexdigest()
                for _ in range(30)
            ]
            for lam in (0.0, 0.1):
                stem = f"{seed}/style_encoder_lambda{lam}"
                cfg = read(stem + "_config.json")
                m = read(stem + "_metrics.json")
                check(cfg["initial_sha256"] == initial and cfg["batch_sha256"] == orders)
                if lam:
                    check(cfg["initial_sha256"] == configs[-1]["initial_sha256"])
                check(cfg["checkpoint_sha256"] == hashes[stem + ".pt"])
                check(cfg["seed"] == seed == m["seed"] and cfg["lambda"] == lam == m["lambda"])
                best = max(cfg["history"], key=lambda r: r["dry_f1"])
                check(
                    len(cfg["history"]) == 30
                    and best["epoch"] == cfg["selected_epoch"] == m["epoch"]
                )
                net = train._build_style_encoder("cpu")
                net.load_state_dict(
                    torch.load(
                        io.BytesIO(z.read(stem + ".pt")), map_location="cpu", weights_only=True
                    )
                )
                saved = np.load(
                    io.BytesIO(z.read(stem + "_validation.npy")), allow_pickle=False
                )
                check(saved.shape == (112, 2, 4) and np.isfinite(saved).all())
                for i, view in enumerate(("dry", "wet")):
                    scores = metrics.emotion(y, saved[:, i].argmax(1))
                    check(scores["confusion"] == m[view]["confusion"])
                    check(
                        np.isclose(scores["macro_f1"], m[view + "_f1"])
                        and m[view + "_f1"] == best[view + "_f1"]
                    )
                zval, logits = net.eval().requires_grad_(False)(tx)
                err = float(abs(logits.numpy() - saved).max())
                print(
                    seed,
                    lam,
                    err,
                    (logits.numpy().argmax(2) != saved.argmax(2)).sum(),
                    flush=True,
                )
                check(err < 1e-5)
                for key, value in metrics.representation(zval.numpy()).items():
                    check(np.allclose(m[key], value, atol=1e-5))
                configs.append(cfg)
                results.append(m)
        summary = metrics.summarize(results)
        check(summary == read("summary.json"))
        out.mkdir(parents=True, exist_ok=True)
        save(out / "summary.json", summary)
        save(out / "diagnostics.json", results)
        save(out / "training.json", configs)
        save(out / "provenance.json", dict(metadata=meta, zip_sha256=PIN, sha256=hashes))
        for name in ("scores.csv", "changes.csv"):
            (out / name).write_bytes(z.read(name).replace(b"\r\n", b"\n"))
        for name in ("curves.png", "confusion.png"):
            (cache / name).write_bytes(z.read(name))


if __name__ == "__main__":
    import sys

    verify(*map(Path, sys.argv[1:]))
