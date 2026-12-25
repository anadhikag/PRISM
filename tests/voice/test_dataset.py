"""Member 2 • RAVDESS dataset tests."""

import json
import zipfile
from pathlib import Path

import pytest

from prism.voice.train import (
    _deterministic_seed,
    _parse_ravdess_filename,
    augment_training,
    prepare_dataset,
)


def test_parse_ravdess_filename():
    """All seven RAVDESS filename fields must be parsed correctly."""
    parsed = _parse_ravdess_filename("03-01-04-01-02-01-12.wav")
    assert parsed == {
        "modality": "03",
        "vocal_channel": "01",
        "emotion_code": "04",
        "intensity": "01",
        "statement": "02",
        "repetition": "01",
        "actor": "12",
    }


def test_parse_kept_emotions():
    """Kept emotion codes: 01 neutral, 03 happy, 04 sad, 05 angry."""
    from prism.voice.train import KEEP_EMOTIONS, EMOTION_LABELS
    assert KEEP_EMOTIONS == {"01", "03", "04", "05"}
    assert EMOTION_LABELS == ["neutral", "happy", "sad", "angry"]


def test_actor_splits_no_overlap():
    """Actors must be split without overlap: train 01-16, val 17-20, test 21-24."""
    from prism.voice.train import TRAIN_ACTORS, VAL_ACTORS, TEST_ACTORS
    assert len(TRAIN_ACTORS) == 16
    assert len(VAL_ACTORS) == 4
    assert len(TEST_ACTORS) == 4
    assert set(TRAIN_ACTORS).isdisjoint(set(VAL_ACTORS))
    assert set(TRAIN_ACTORS).isdisjoint(set(TEST_ACTORS))
    assert set(VAL_ACTORS).isdisjoint(set(TEST_ACTORS))


def test_deterministic_seed_disjoint():
    """Different decay settings must produce disjoint seeds."""
    s1 = _deterministic_seed("01", "02", "01", 0.35)
    s2 = _deterministic_seed("01", "02", "01", 1.8)
    assert s1 != s2

    # Same inputs -> same seed (deterministic).
    s3 = _deterministic_seed("01", "02", "01", 0.35)
    assert s1 == s3


@pytest.mark.slow
def test_prepare_dataset_structure(tmp_path):
    """Dataset preparation must produce a valid manifest with correct splits."""
    # This test requires a RAVDESS zip; it will skip if unavailable.
    zip_path = None
    # Look for a locally supplied zip.
    for candidate in [tmp_path / "Audio_Speech_Actors_01-24.zip",
                      Path("Audio_Speech_Actors_01-24.zip")]:
        if candidate.exists():
            zip_path = candidate
            break

    if zip_path is None:
        pytest.skip("RAVDESS zip not available")

    manifest = prepare_dataset(tmp_path, zip_path)

    assert manifest["n_train"] > 0
    assert manifest["n_val"] > 0
    assert manifest["n_test"] > 0

    # No actor overlap between splits.
    train_actors = {r["actor"] for r in manifest["train"]}
    val_actors = {r["actor"] for r in manifest["val"]}
    test_actors = {r["actor"] for r in manifest["test"]}
    assert train_actors.isdisjoint(val_actors)
    assert train_actors.isdisjoint(test_actors)
    assert val_actors.isdisjoint(test_actors)

    # Only kept emotion codes.
    for r in manifest["train"] + manifest["val"] + manifest["test"]:
        assert r["emotion_code"] in {"01", "03", "04", "05"}
        assert r["emotion"] in {"neutral", "happy", "sad", "angry"}

    # Manifest saved.
    assert (tmp_path / "dataset_manifest.json").exists()


@pytest.mark.slow
def test_augmentation_paired_dry_wet(tmp_path):
    """Augmentation must generate paired dry/wet versions with correct properties."""
    from prism.voice.train import augment_training

    manifest = {
        "train": [
            {
                "path": str(tmp_path / "test_dry.wav"),
                "actor": "01",
                "emotion": "neutral",
                "emotion_code": "01",
                "statement": "01",
                "repetition": "01",
                "decay_s": 0.35,
            }
        ]
    }

    # Create a synthetic source WAV.
    import numpy as np
    import soundfile as sf

    t = np.arange(16000) / 16000
    x = (0.3 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
    sf.write(tmp_path / "test_dry.wav", x, 16000)

    samples = augment_training(manifest, tmp_path / "augmented")

    assert len(samples) == 1
    s = samples[0]
    assert Path(s["dry_path"]).exists()
    assert Path(s["wet_path"]).exists()
    assert s["decay_s"] in (0.35, 1.8)
    assert s["n_samples"] == 16000

    # Wet trimmed to source length.
    x_dry, sr = sf.read(s["dry_path"], always_2d=False)
    x_wet, _ = sf.read(s["wet_path"], always_2d=False)
    assert len(x_dry) == len(x_wet) == s["n_samples"]

    # Augmentation manifest saved.
    assert (tmp_path / "augmented" / "augmentation_manifest.json").exists()

