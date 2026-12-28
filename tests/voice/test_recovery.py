"""Synthetic fixtures only, including all validation-shaped filenames."""

import io
import json
from itertools import product
from zipfile import ZipFile

import numpy as np
import pytest

from prism.voice import recovery, train
from prism.voice import recovery_data as d
from prism.voice import recovery_metrics as metrics


def members(actors, emotions=("01", "03", "04", "05")):
    for a, e, i, s, r in product(actors, emotions, [1, 2], [1, 2], [1, 2]):
        if e != "01" or i == 1:
            yield f"Actor_{a:02}/03-01-{e}-{i:02}-{s:02}-{r:02}-{a:02}.wav"


def test_partition(tmp_path):
    path = tmp_path / train.RAVDESS_ZIP_NAME
    with ZipFile(path, "w") as z:
        for member in members(range(1, 25)):
            z.writestr(member, b"metadata only")
    rows = d.inspect_archive(path)
    assert [sum(r["split"] == k for r in rows) for k in d.ACTORS] == [448, 112, 112]
    manifest = d.development(rows)
    assert len({r["seed"] for r in manifest}) == 560
    assert {r["actor"] for r in manifest} == set(train.TRAIN_ACTORS + train.VAL_ACTORS)
    assert all(a == b and a for a, b in d.balance(manifest).values())
    assert d.assignment(dict(rows[0], split="val"))["seed"] != manifest[0]["seed"]
    with pytest.raises(ValueError):
        d.development(rows + rows[:1])
    with pytest.raises(ValueError):
        d.features(path, [d.assignment(rows[-1])], tmp_path, {})
    for bad in (
        "03-01-01-02-01-01-01",
        "03-01-09-01-01-01-01",
        "03-01-04-01-01-01-02",
        "03-01",
    ):
        with pytest.raises(ValueError):
            d.parse("Actor_01/" + bad + ".wav")


@pytest.mark.parametrize("decay", [0.35, 1.8])
def test_room(decay):
    h = d.rir(decay, 8)
    assert len(h) == int(np.ceil(16000 * decay))
    assert np.array_equal(h, d.rir(decay, 8))
    assert not np.array_equal(h[480:], d.rir(decay, 9)[480:])
    assert np.linalg.norm(h) == pytest.approx(1.0)
    base = h / h[0]
    assert np.flatnonzero(base[:480]).tolist() == [0, 192, 464]
    assert base[[192, 464]] == pytest.approx([0.28, 0.17])
    late = np.random.default_rng(8).normal(size=len(h) - 480) * 10 ** (
        -3 * np.arange(480, len(h)) / (16000 * decay)
    )
    np.testing.assert_allclose(base[480:], late * 0.45 / np.linalg.norm(late))
    x = np.sin(np.arange(20000) * 0.03)
    before = x.copy()
    dry, wet = d.pair(x, decay, 8)
    assert np.array_equal(x, before)
    assert len(dry) == len(wet) == len(x)
    assert max(abs(dry).max(), abs(wet).max()) <= 1
    assert np.linalg.norm(dry) == pytest.approx(np.linalg.norm(wet), rel=1e-6)


def test_statistics():
    rows = [dict(actor="01", split="train"), dict(actor="17", split="val")]
    raw = np.arange(40, dtype=float).reshape(2, 2, 10)
    raw[0, 0, :4] = np.nan
    pre, x = d.preprocess(rows, raw)
    assert pre.medians[0] == 10 and pre.means[4] == 9 and pre.stds[4] == 5
    assert np.isfinite(x).all()
    raw[1] += 10000
    assert np.array_equal(d.preprocess(rows, raw)[0].means, pre.means)
    with pytest.raises(ValueError):
        d.partition(rows + [dict(actor="21", split="val")])
    z = np.zeros((2, 2, 8))
    z[:, 1, 0] = 4
    m = metrics.representation(z)
    assert m["mse"] == 2 and m["euclidean"] == 4 and m["near_constant"] == 7 / 8
    assert train.extract_style_features(np.zeros(16000), f0=np.zeros(101))[4] == pytest.approx(
        np.log(1e-8)
    )


def test_probes():
    pytest.importorskip("sklearn")
    rows = [dict(actor="01", split="train"), dict(actor="17", split="val")]
    with pytest.raises(ValueError):
        metrics.probes(rows, np.zeros((2, 1, 8)))
    with pytest.raises(ValueError):
        metrics.probes([rows[0], dict(actor="01", split="val")], np.zeros((2, 2, 8)))
    assert metrics.emotion([0, 1, 2, 3], [0, 1, 3, 3])["angry_fp"] == 1
    examples = [
        dict.fromkeys(
            (
                "dry_f1",
                "wet_f1",
                "logistic",
                "forest",
                "mse",
                "euclidean",
                "mean_norm",
                "near_constant",
                "train_loss",
                "val_loss",
            ),
            seed - lam,
        )
        | {"seed": seed, "lambda": lam}
        for seed in [1, 2, 3]
        for lam in [0.0, 0.1]
    ]
    result = metrics.summarize(examples)
    assert result["mean_wet_tradeoff"]
    assert result["aggregate"]["baseline"]["dry_f1"]["sample_sd"] == 1


@pytest.mark.slow
def test_recovery_smoke(tmp_path, monkeypatch):
    import soundfile as sf

    path = tmp_path / "synthetic.zip"
    with ZipFile(path, "w") as z:
        for j, member in enumerate(members([1, 2, 17])):
            buf = io.BytesIO()
            t = np.arange(8100 + 10 * j) / 16000
            sf.write(buf, 0.3 * np.sin(2 * np.pi * (130 + j) * t), 16000, format="WAV")
            z.writestr(member, buf.getvalue())
    rows = d.development([d.parse(m) for m in members([1, 2, 17])])
    meta = d.provenance(path)
    cache = tmp_path / "cache"
    raw = d.features(path, rows, cache, meta)
    assert raw.shape == (84, 2, 10)
    assert np.isfinite(raw).all()
    with monkeypatch.context() as patch:
        patch.setattr(train, "extract_style_features", lambda x: pytest.fail("cache miss"))
        np.testing.assert_array_equal(raw, d.features(path, rows, cache, meta))
        patch.setattr(d, "SCHEMA", "changed")
        with pytest.raises(ValueError):
            d.features(path, rows, cache, meta)
    with ZipFile(path, "a") as z:
        z.comment = b"changed"
    with pytest.raises(ValueError):
        d.features(path, rows, cache, meta)
    out = tmp_path / "development"
    records, summary = recovery.experiment(rows, raw, out, meta, "synthetic", smoke=True)
    assert len(records) == 6 and len(summary["changes"]) == 3
    for seed in recovery.SEEDS:
        configs = [json.loads(p.read_text()) for p in (out / str(seed)).glob("*_config.json")]
        a, b = configs
        assert (
            a["batch_sha256"] == b["batch_sha256"]
            and a["initial_sha256"] == b["initial_sha256"]
        )
        assert len(set(a["batch_sha256"])) == 2
        for cfg in configs:
            assert cfg["max_logit_error"] <= 1e-5
            f = [h["dry_f1"] for h in cfg["history"]]
            assert cfg["selected_epoch"] == 1 + f.index(max(f))
    recovery.plots(out, records)
    (out / "private.wav").write_bytes(b"unrelated")
    with ZipFile(recovery.export(out)) as z:
        assert len([n for n in z.namelist() if n.endswith(".pt")]) == 6
        assert {
            "scores.csv",
            "summary.json",
            "manifest.json",
            "curves.png",
            "confusion.png",
            "sha256.json",
        } <= set(z.namelist())
        assert "private.wav" not in z.namelist()
