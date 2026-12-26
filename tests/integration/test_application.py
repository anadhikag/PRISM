"""Offline integration checks. No external recordings, model loading or downloads."""

import json
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import gradio as gr
import numpy as np
import pytest

from pipeline import Modules, Settings, generate
from prism.acoustics import api as acoustics
from prism.content import api, report
from prism.ui import callbacks as cb
from prism.ui import evidence
from prism.voice import api as voice
from tests.contract import doubles as d


def voiced(x):
    result = d.style(x)
    hz = 200.0 if x[0] == 0 else 220.0
    result.update(f0_hz=hz, emotion="angry")
    result["pitch_track"][1] = hz
    return result


ops = Modules(d.transcribe, d.speaker, voiced, d.estimate, d.modify, d.render)
defaults = (*cb.reset(0), *cb.reset(1))


def ready(x, modules=ops):
    t = cb.Take()
    t.replace(x)
    cb.analyse_take(t.run_id, t, "", modules)
    return t


def submit(t, values=defaults):
    return cb.begin(t, t.run_id, *values)[0]


def test_wiring():
    assert cb.CONTENT == Modules(
        api.transcribe,
        voice.speaker,
        voice.style,
        acoustics.estimate,
        voice.modify,
        acoustics.render,
    )


def test_full(one_second):
    one_second[0] = 0
    calls = []

    def modify(x, **kwargs):
        assert not x.flags.writeable
        np.testing.assert_array_equal(x, one_second)
        calls.append("modify")
        out = x.copy()
        out[0] = 0.1
        return out

    def render(x, **kwargs):
        assert not x.flags.writeable and x[0] == np.float32(0.1)
        calls.append("render")
        return np.pad(x, (0, 999))

    def track(fn):
        def call(x):
            assert len(x) == len(one_second) and not x.flags.writeable
            calls.append(fn.__name__)
            return fn(x)

        return call

    modules = Modules(
        track(d.transcribe),
        track(d.speaker),
        track(voiced),
        track(lambda x: dict(d.estimate(x), room="medium")),
        modify,
        render,
    )
    t = ready(one_second, modules)
    ticket = submit(t)
    assert not cb.download(t, t.run_id, t.draft)
    cb.finish(t, ticket, modules)
    stages = ["transcribe", "speaker", "voiced", "<lambda>"]
    expected = stages + (["modify", "render"] + stages) * 2
    assert calls == expected
    np.testing.assert_array_equal(t.source, one_second)
    assert t.evaluations()["A"]["disagreement"] == 0 and t.evaluations()["A"]["wer"] is None
    cb.confirm_reference(t, t.run_id, "test")
    assert t.evaluations()["A"]["wer"] == 1
    with ZipFile(BytesIO(report.build_zip(t)[1])) as z:
        raw = z.read("report.json")
        assert b"vector" not in raw and b"pitch_track" not in raw
        doc = json.loads(raw)
        assert doc["schema_version"] == "2.0"
        assert doc["comparison"] == dict(mode="controlled", factors=["room"])
        assert set(z.namelist()) == {"source.wav", "A.wav", "B.wav", "report.json"}
        for key in "AB":
            r = doc["clips"][key]
            assert r["source_id"] == t.run_id and r["generation_id"]
            assert len(r["stage_seconds"]) == 6
            assert r["analysis_samples"] == 16000 and r["sample_count"] == 16999
            assert r["measured"]["room"] == "medium" and r["requested"]["room"] != "medium"
            m = r["measured"]
            assert m["cosine"] == 1 and m["absolute_pitch_drift"] == m[
                "pitch_drift"
            ] == pytest.approx(12 * np.log2(1.1))
    assert calls == expected
    assert cb.settings_changed(t, t.run_id, "A")[-1] == ""
    assert t.recording("A")[0] is None and t.recording("B")[0] is not None


@pytest.mark.parametrize(
    "bad", [lambda x: x[:-1], lambda x: x.astype(float), lambda x: x * np.nan]
)
def test_pitch_contract(one_second, bad):
    with pytest.raises(ValueError):
        generate(
            one_second,
            Settings(),
            replace(ops, modify=lambda x, **kw: bad(x), render=lambda *a, **kw: pytest.fail()),
            controlled=True,
        )
    assert (
        generate(one_second, Settings(), ops, controlled=True).audio.tobytes()
        == one_second.tobytes()
    )


@pytest.mark.parametrize("event", ["reset", "change_back", "replace", "clear", "newer"])
def test_pending(one_second, event):
    t = ready(one_second)
    other = ready(-one_second)
    ticket = submit(t)
    token = t.run_id

    def interrupt(x, **kwargs):
        if kwargs["room"] == "bedroom":
            if event == "newer":
                submit(t)
            elif event in ("replace", "clear"):
                t.replace(None if event == "clear" else -one_second)
            else:
                cb.settings_changed(t, token, "A")
                if event == "change_back":
                    cb.settings_changed(t, token, "A")
        return x.copy()

    result = cb.finish(t, ticket, replace(ops, render=interrupt))
    assert "A" not in t.variants and result[0] == gr.skip()
    assert ("B" in t.variants) == (event in ("reset", "change_back"))
    assert other.run_id != t.run_id and not other.jobs and not other.variants
    assert not cb.download(other, token, other.draft)


def test_partial(one_second):
    def fail(x):
        raise RuntimeError("private path")

    modules = replace(ops, transcribe=fail, style=d.style, speaker=None)
    t = ready(one_second, modules)
    assert t.analysis.estimate and t.analysis.style and t.analysis.transcribe is None
    cb.finish(t, submit(t, ("dry", "none", 15, 2, *cb.reset(1))), modules)
    assert t.variants["A"].audio is None and t.variants["B"].audio is not None
    assert report.measurements(t, "B")["pitch_drift"] is None
    assert "private" not in evidence.comparison(t)
    assert "Emotion · experimental" in evidence.factors(t.analysis)[1]
    assert "<svg" not in evidence.contour([None])
    assert evidence.contour([200.0, None, 220.0]).count("h0") == 2


@pytest.mark.parametrize(
    ("a", "b", "mode"),
    [
        (Settings(), Settings(snr_db=20), "identical"),
        (Settings(), Settings(noise="forest", snr_db=10), "controlled"),
        (Settings(), Settings(room="hall", semitones=2), "exploratory"),
    ],
)
def test_modes(one_second, a, b, mode):
    t = ready(one_second)
    for k, s in zip("AB", (a, b), strict=True):
        t.publish(t.run_id, k, generate(t.source, s, ops, controlled=True))
    assert t.mode()["mode"] == mode
