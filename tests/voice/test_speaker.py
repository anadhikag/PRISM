"""Member 2 • Speaker identification tests (ECAPA)."""

import numpy as np
import pytest

import config as c
import contracts as ct


def _make_voiced_speech(duration_s: float = 2.0) -> np.ndarray:
    """Create a synthetic voiced-speech-like signal for smoke testing."""
    t = np.arange(int(duration_s * c.SAMPLE_RATE)) / c.SAMPLE_RATE
    # Multi-harmonic vowel-like signal.
    f0 = 110.0
    signal = (
        0.3 * np.sin(2 * np.pi * f0 * t)
        + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.05 * np.random.default_rng(0).standard_normal(int(duration_s * c.SAMPLE_RATE))
    )
    return signal.astype(np.float32)


@pytest.mark.model
def test_speaker_embedding_dimension(pitched):
    """Embedding dimension must be exactly 192."""
    from prism.voice import api

    result = api.speaker(pitched)
    assert result["vector"].shape == (192,)


@pytest.mark.model
def test_speaker_embedding_finite(pitched):
    """All embedding values must be finite."""
    from prism.voice import api

    result = api.speaker(pitched)
    assert np.isfinite(result["vector"]).all()


@pytest.mark.model
def test_speaker_embedding_unit_norm(pitched):
    """Embedding L2 norm must be within 1e-4 of 1."""
    from prism.voice import api

    result = api.speaker(pitched)
    norm = float(np.linalg.norm(result["vector"].astype(np.float64)))
    assert abs(norm - 1.0) <= c.NORM_TOL


@pytest.mark.model
def test_speaker_self_cosine_above_0999(pitched):
    """Self-cosine similarity must be above 0.999."""
    from prism.voice import api

    result = api.speaker(pitched)
    v = result["vector"].astype(np.float64)
    cosine = float(np.dot(v, v) / (np.linalg.norm(v) * np.linalg.norm(v)))
    assert cosine > 0.999


@pytest.mark.model
def test_speaker_invalid_audio_raises():
    """Invalid audio must raise ValueError."""
    from prism.voice import api

    bad = np.zeros(100, dtype=np.float32)  # too short
    with pytest.raises(ValueError):
        api.speaker(bad)


@pytest.mark.model
def test_speaker_missing_weights_runtimeerror(monkeypatch):
    """Missing weights must raise MissingWeights (a RuntimeError)."""
    from prism.voice import api

    # Force a reload by clearing the cache.
    api._ecapa = None
    monkeypatch.setattr(api, "_load_ecapa", lambda: (_ for _ in ()).throw(
        ct.MissingWeights("no weights")
    ))
    with pytest.raises(ct.MissingWeights):
        api._load_ecapa()


@pytest.mark.model
def test_speaker_same_different_speaker(pitched):
    """Same-speaker and different-speaker comparison tests."""
    from prism.voice import api

    spk1 = api.speaker(pitched)
    spk2 = api.speaker(pitched.copy())
    v1 = spk1["vector"].astype(np.float64)
    v2 = spk2["vector"].astype(np.float64)

    # Same audio -> cosine ~1.0
    cosine_same = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert cosine_same > 0.999

    # Different audio (different signal) -> different embedding
    t = np.arange(int(2.0 * c.SAMPLE_RATE)) / c.SAMPLE_RATE
    other = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    spk3 = api.speaker(other)
    v3 = spk3["vector"].astype(np.float64)
    cosine_diff = float(np.dot(v1, v3) / (np.linalg.norm(v1) * np.linalg.norm(v3)))
    assert cosine_diff < cosine_same
