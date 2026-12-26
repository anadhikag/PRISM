"""Member 2 • Speaker identification tests (ECAPA)."""

import numpy as np
import pytest

import config as c
import contracts as ct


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


def test_speaker_missing_weights(monkeypatch, tmp_path, pitched):
    from prism.voice import api

    monkeypatch.setattr(api, "_ecapa", None)
    monkeypatch.setattr(c, "CACHE", tmp_path)
    with pytest.raises(ct.MissingWeights, match="embedding_model.ckpt"):
        api.speaker(pitched)


def test_lazy_cache(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from prism.voice import api

    calls = []

    def build(path):
        calls.append(path)
        return object()

    monkeypatch.setattr(api, "_ecapa", None)
    monkeypatch.setattr(api.fetch, "verify", lambda path: None)
    monkeypatch.setattr(api, "_build_ecapa", build)
    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(lambda _: api._load_ecapa(), range(8)))
    assert len(calls) == 1
    assert all(model is models[0] for model in models)


@pytest.mark.model
def test_speaker_repeated_audio(pitched):
    from prism.voice import api

    before = pitched.copy()
    v = api.speaker(pitched)["vector"]
    ct.validate_vector(v)
    assert np.dot(v, api.speaker(pitched)["vector"]) > 0.999
    np.testing.assert_array_equal(pitched, before)
