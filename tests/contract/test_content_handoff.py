"""Test session and evidence boundaries with synthetic teammate operations only."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from contracts import MissingWeights
from pipeline import Comparison, Modules, Settings, generate
from prism.content.report import build_zip
from prism.ui import callbacks as cb
from prism.ui.evidence import comparison
from tests.contract import doubles


@pytest.mark.parametrize(
    "case",
    ["full", "content", "no_voice", "no_acoustics", "no_asr", "no_b", "one_style", "unknown"],
)
def test_handoff(case, ten_seconds):
    pytest.importorskip("jiwer")
    calls = []

    def recognize(x):
        assert not x.flags.writeable
        calls.append(len(x))
        return {"text": f"take {len(x)}"}

    def style(x):
        if case == "one_style" and len(x) == 192000:
            raise MissingWeights("private location")
        result = doubles.style(x)
        if case != "unknown":
            result.update(f0_hz=180.0, emotion="happy")
            result["pitch_track"][1] = 180.0
        return result

    def render(x, *, room="dry", noise="none", snr_db=15.0, seed=42):
        if case == "no_b" and room == "cathedral":
            raise MissingWeights("private location")
        return np.pad(x, (0, {"dry": 0, "bedroom": 32000, "cathedral": 160000}[room]))

    def estimate(x):
        result = doubles.estimate(x)
        if case != "unknown":
            result["room"] = {160000: "dry", 192000: "short", 320000: "long"}[len(x)]
        return result

    voice = case not in ("no_voice", "content")
    acoustics = case not in ("no_acoustics", "content")
    modules = Modules(
        transcribe=None if case == "no_asr" else recognize,
        speaker=doubles.speaker if voice else None,
        style=style if voice else None,
        modify=doubles.modify if voice else None,
        estimate=estimate if acoustics else None,
        render=render if acoustics else None,
    )
    take = cb.Take(path="source.wav")
    take.replace(ten_seconds)
    token = take.run_id
    cb.analyse_take(take.path, take, "", modules)
    for key, room in zip("AB", ("bedroom", "cathedral"), strict=True):
        v = generate(take.source, Settings(room=room), modules)
        assert take.publish(token, key, v)
    for key, v in take.variants.items():
        if v.audio is not None and voice:
            u = take.analysis.speaker["vector"]
            w = v.measured.speaker["vector"]
            take.comparisons[key] = Comparison(cosine=float(u @ w))
    for text in ("take", "take 1", "take 160000"):
        cb.edit(take, token, text)
    for _ in range(2):
        cb.confirm_reference(take, token, text)
    html = comparison(take)
    assert "private" not in html
    assert take.provenance == "confirmed" and take.draft == text
    with ZipFile(BytesIO(build_zip(take)[1])) as archive:
        raw = archive.read("report.json")
        assert all(s not in raw for s in (b"vector", b"private", b"pitch_track"))
        doc = json.loads(raw, parse_constant=pytest.fail)
        assert doc["run_id"] == token
        lengths = []
        for key, size in zip(("source", "A", "B"), (160000, 192000, 320000), strict=True):
            row = doc["clips"][key]
            if key != "source" and (not acoustics or (key == "B" and case == "no_b")):
                assert not row["available"] and row["filename"] is None
                assert "render unavailable" in html and key + ".wav" not in archive.namelist()
                continue
            lengths.append(size)
            assert (
                row["sample_count"]
                == size
                == sf.info(BytesIO(archive.read(key + ".wav"))).frames
            )
            assert row["evaluation"] == take.evaluations()[key]
            if case == "no_asr":
                assert row["transcript"] is row["evaluation"]["wer"] is None
                assert "transcribe unavailable" in html
            else:
                assert row["transcript"] == f"take {size}"
                assert f"WER {row['evaluation']['wer']:.2%}" in html
            m = row["measured"]
            assert m["scene"] is m["snr_db"] is m["rt60_s"] is None
            if voice and key != "source":
                assert type(m["cosine"]) is float and m["cosine"] == 1.0
                assert "<td>1.0</td>" in html
            else:
                assert m["cosine"] is None
            if voice and case != "unknown" and not (case == "one_style" and key == "A"):
                assert m["emotion"] == "happy" and m["f0_hz"] == 180.0
                assert "<td>happy</td>" in html
            else:
                assert m["f0_hz"] is m["emotion"] is None
            if acoustics and case != "unknown":
                assert m["room"] == {"source": "dry", "A": "short", "B": "long"}[key]
                assert f"<td>{m['room']}</td>" in html
            else:
                assert m["room"] is None
    assert calls == ([] if case == "no_asr" else lengths)
    np.testing.assert_array_equal(take.source, ten_seconds)
