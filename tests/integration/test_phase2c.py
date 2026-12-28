import numpy as np
import pytest

from scripts.research import speech_final as s
from scripts.research import voice_final as v


def test_corpus():
    a = dict(
        id="a",
        hits=1,
        substitutions=0,
        deletions=0,
        insertions=0,
        reference_words=1,
        hypothesis_words=1,
        wer=0,
        cosine=1,
        drift=None,
    )
    b = dict(
        a,
        id="b",
        hits=2,
        reference_words=3,
        deletions=1,
        wer=1 / 3,
        hypothesis_words=2,
        cosine=0.8,
        drift=2,
    )
    score = s.corpus([a, b])
    assert score["wer"] == 0.25 and score["cosine"] == 0.9
    assert score["drift_missing"] == 1 and score["drift"] == 2
    assert score["wer_worst"] == "b"


def test_transfer():
    x = np.random.default_rng(1).normal(0, 0.05, 16000).astype("float32")
    for decay, preset in [(0.35, "bedroom"), (1.8, "cathedral")]:
        assert np.array_equal(
            v.transfer(x, dict(seed=45, decay=decay)),
            s.api.render(x, room=preset, seed=45)[: len(x)],
        )


def test_truth_and_freeze():
    assert v.FROZEN_EXPORT_SHA256 == s.f.b.PIN
    with pytest.raises(ValueError):
        s.f.require(False)
    pytest.importorskip("sklearn")
    rows = [dict(condition="quiet", truth=k, original=k, corrected="dry") for k in s.c.LABELS]
    scores = s.summarize(rows)["quiet"]
    assert scores["original"]["macro_f1"] == 1
    assert scores["corrected"]["macro_f1"] == pytest.approx(0.1)


def test_transfer_resampling_overshoot():
    x = np.linspace(-1.01, 1.02, 16000, dtype=np.float32)
    before = x.copy()
    result = v.transfer(x, dict(seed=45, decay=0.35))
    expected = s.api.render(x / np.abs(x).max(), room="bedroom", seed=45)
    np.testing.assert_array_equal(result, expected[: len(x)])
    np.testing.assert_array_equal(x, before)
