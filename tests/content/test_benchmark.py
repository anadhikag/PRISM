from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import pytest

from prism.content import benchmark as b
from prism.content import fetch
from prism.content.dataset import Clip


def test_paired(monkeypatch, one_second):
    pytest.importorskip("jiwer")
    pytest.importorskip("psutil")
    clips = [Clip("25-1-0000", 16000, b"", "a"), Clip("26-1-0000", 16000, b"", "a b c d")]
    monkeypatch.setattr(Clip, "samples", lambda self: one_second)
    monkeypatch.setattr(fetch, "verified_model", lambda name: name)
    monkeypatch.setattr(b.api, "load_model", lambda path: path)
    ids = []
    for model in fetch.MODELS:
        ticks = iter([0, 9, 0, 1, 2, 5, 6, 8, 10, 14, 15, 18, 20, 25])
        monkeypatch.setattr(b, "perf_counter", ticks.__next__)
        decode = Mock(side_effect=["warm", "b", "a", "a"] + ["a b c d"] * 3)
        monkeypatch.setattr(b.api, "decode", decode)
        with pytest.raises(ValueError, match="Non-validation"):
            b.evaluate(model, clips, [25])
        rows = b.evaluate(model, clips, [25, 26])
        ids.append([r["utterance_id"] for r in rows])
        result = b.aggregate(rows)
        assert result["valid"] == 2 and decode.call_count == 7
        assert result["wer"] == result["number_wer"] == 1 / 5
        assert result["init_s"] == 9 and result["median_s"] == 3
        assert result["estimated_5s"] == 15 and result["inconsistent"] == [clips[0].uid]
        rows[0]["failure"] = "RuntimeError"
        assert b.aggregate(rows)["failed"] == [clips[0].uid]
    assert ids[0] == ids[1]


@pytest.mark.parametrize(
    ("tiny", "base", "winner"),
    [
        ((1, 0.2), (2, 0.1), "base.en"),
        ((2, 0.1), (1, 0.1), "tiny.en"),
        ((1, 0.2), (4, 0.1), "tiny.en"),
        ((4, 0.1), (3, 0.2), "base.en"),
        ((4, 0.2), (5, 0.1), "tiny.en (provisional, both missed latency)"),
    ],
)
def test_selection(tiny, base, winner):
    results = {
        name: dict(estimated_5s=t, wer=w, valid=10, failed=[])
        for name, (t, w) in zip(fetch.MODELS, [tiny, base], strict=True)
    }
    assert b.recommend(results) == winner
    results["base.en"]["valid"] = 9
    assert b.recommend(results) is None


def test_base_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.config, "CACHE", tmp_path)
    monkeypatch.setattr(fetch, "BASE_SHA256", {"model.bin": sha256(b"model").hexdigest()})
    download = Mock(return_value=BytesIO(b"model"))
    monkeypatch.setattr(fetch, "urlopen", download)
    fetch.fetch("base.en")
    fetch.fetch("base.en")
    assert download.call_count == 1
    assert fetch.BASE_REVISION in download.call_args.args[0]
    assert fetch.verified_model("base.en") != fetch.model_dir()
    assert fetch.directory_for("tiny.en") == fetch.model_dir()
