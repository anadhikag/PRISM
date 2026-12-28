"""Mechanics of training and estimate() on synthetic bursts. Says nothing about accuracy."""

import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import config
import contracts as ct
from prism.acoustics import api, assets, features, model, train


def test_missing_model(tmp_path, monkeypatch, one_second):
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.setattr(assets, "BUNDLED", tmp_path / "no-such-bundle")
    with pytest.raises(ct.MissingWeights):
        api.estimate(one_second)


def test_bundle_seeds_an_empty_cache(tmp_path, monkeypatch, five_seconds):
    """Once prism/acoustics/artifacts/ is unzipped locally, an empty cache still works."""
    if not (assets.BUNDLED / "model/room_rf.joblib").is_file():
        pytest.skip("prism/acoustics/artifacts/ is not unzipped locally (kept out of git)")
    monkeypatch.setattr(config, "CACHE", tmp_path)
    result = api.estimate(five_seconds)
    ct.validate_result("estimate", result)
    assert (tmp_path / "acoustics/model/room_rf.joblib").is_file()


def test_features_ignore_gain(seeded_noise):
    window = features.windows(seeded_noise)[0]
    assert window.size == 32_000
    np.testing.assert_allclose(
        features.extract(window), features.extract(window * 0.1), atol=1e-3
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("sklearn")
    base = tmp_path_factory.mktemp("synthetic")
    data = base / "dev-clean"
    for speaker in range(40):
        folder = data / str(100 + speaker) / "1"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(speaker)
        gate = np.repeat(rng.random(30) > 0.4, 1600)
        sf.write(
            folder / f"{100 + speaker}-1-0000.flac", rng.normal(0, 0.1, 48_000) * gate, 16_000
        )
    meta = train.train(data, base / "acoustics", use_noise=False)
    return base, data, meta


def test_training_outputs(trained):
    base, data, meta = trained
    assert meta["val_clips"] == 32 and meta["noise_in_training"] is False
    assert meta["val_macro_f1"] > meta["majority_macro_f1"]
    with open(base / "acoustics/model/manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    speakers = {s: {r["speaker"] for r in rows if r["split"] == s} for s in train.SPEAKERS}
    assert [len(v) for v in speakers.values()] == [24, 8, 8]
    assert max(map(int, speakers["train"])) < min(map(int, speakers["val"]))
    train.check_disjoint(rows)


def test_estimate(trained, monkeypatch, five_seconds):
    base = trained[0]
    monkeypatch.setattr(config, "CACHE", base)
    result = api.estimate(five_seconds)
    ct.validate_result("estimate", result)
    assert result["room"] in model.LABELS.values()
    assert result["scene"] is result["snr_db"] is result["rt60_s"] is None
    assert api.estimate(five_seconds.copy()) == result
    assert api.estimate(np.zeros(16_000, dtype=np.float32))["room"] is None


def test_split_overlap_rejected():
    row = dict(speaker="1", source="a", rir_seed=1, noise_sha256="", split="train")
    with pytest.raises(ValueError):
        train.check_disjoint([row, row | {"split": "val", "source": "b", "rir_seed": 2}])


def test_background_noise_split(tmp_path, trained):
    data = trained[1]
    rng = np.random.default_rng(0)
    for split in train.SPEAKERS:
        (tmp_path / split).mkdir()
        sf.write(tmp_path / split / "n.wav", rng.normal(0, 0.1, 48_000), 16_000)
    rows = train.plan(train.select(data), data, None, train.background_noise(tmp_path))
    assert {r["noise_id"] == "none" for r in rows} == {True, False}
    for row in rows:
        assert row["noise_id"] == "none" or Path(row["noise_id"]).parent.name == row["split"]
    train.render_row(next(r for r in rows if r["noise_id"] != "none"), data, tmp_path)


def test_filenames_never_influence_prediction(trained, monkeypatch, tmp_path, five_seconds):
    """estimate() takes samples only. Renaming or shuffling files on disk cannot change it."""
    base = trained[0]
    monkeypatch.setattr(config, "CACHE", base)
    import inspect

    assert "path" not in inspect.signature(model.predict_room).parameters
    assert "filename" not in inspect.getsource(features.extract)
    before = api.estimate(five_seconds)
    (tmp_path / "zzz_renamed.wav").write_bytes(b"unrelated bytes on disk")
    assert api.estimate(five_seconds) == before
