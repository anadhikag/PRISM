import json
import re
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import gradio as gr
import pytest
import soundfile as sf

import contracts
from pipeline import (
    Analysis,
    Comparison,
    Modules,
    ProcessingWarning,
    Settings,
    Variant,
    generate,
)
from prism.content import api, fetch, report
from prism.ui import callbacks as cb
from prism.ui import evidence
from tests.contract import doubles


@pytest.mark.parametrize("model", [None, "tiny.en", "base.en"])
def test_choice(model, monkeypatch, tmp_path):
    monkeypatch.delenv("PRISM_ASR_MODEL", raising=False)
    if model:
        monkeypatch.setenv("PRISM_ASR_MODEL", model)
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_name", None)
    monkeypatch.setattr(fetch.config, "CACHE", tmp_path)
    name = model or "base.en"
    assert api.metadata()["model"] == name
    assert api.metadata()["revision"] == fetch.specification(name)[1]
    with pytest.raises(contracts.MissingWeights, match=f"--model {name}"):
        api.get_model()
    monkeypatch.setattr(api, "verified_model", lambda: tmp_path)
    monkeypatch.setattr(api, "load_model", lambda path: object())
    assert api.get_model() is api.get_model()
    monkeypatch.setenv("PRISM_ASR_MODEL", "unsupported")
    with pytest.raises(ValueError, match="PRISM_ASR_MODEL"):
        api.get_model()


@pytest.fixture
def take(one_second):
    t = cb.Take()
    t.replace(one_second)
    t.path = "take.wav"
    cb.analyse_take(
        t.path,
        t,
        "",
        replace(doubles.DISCONNECTED, transcribe=doubles.transcribe),
    )
    return t


def test_reference(take):
    pytest.importorskip("jiwer")
    token = take.run_id
    assert take.provenance == "asr" and take.draft == "test fixture"
    assert take.evaluations()["source"]["wer"] is None
    cb.confirm_reference(take, token, take.draft)
    assert take.evaluations()["source"]["wer"] == 0
    assert cb.edit(take, token, "new fixture")[-1] == ""
    assert take.provenance == "edited" and take.transcript("source") == "test fixture"
    assert take.evaluations()["source"]["wer"] is None
    cb.confirm_reference(take, token, take.draft)
    cb.analyse_take(
        take.path,
        take,
        take.draft,
        replace(doubles.DISCONNECTED, transcribe=doubles.transcribe),
    )
    assert take.provenance == "confirmed" and take.draft == "new fixture"
    assert "WER 50.00%" in evidence.comparison(take)
    take.replace(take.source)
    assert not take.draft and take.provenance == "none"
    assert cb.confirm_reference(take, token, "bad") == (gr.skip(),) * 6
    assert not cb.download(take, token, "")
    assert take.evaluations()["source"]["wer"] is None


@pytest.mark.parametrize("bad", ["", "   ", "!?"])
def test_invalid(take, bad):
    cb.edit(take, take.run_id, bad)
    assert "one word" in cb.confirm_reference(take, take.run_id, bad)[0]
    assert take.provenance == "edited"


def test_pending(take):
    def during(x):
        assert not cb.download(take, take.run_id, take.draft)
        cb.edit(take, take.run_id, "new draft")
        return {"text": "late"}

    take.replace(take.source)
    assert (
        cb.analyse_take(
            take.path,
            take,
            "",
            replace(doubles.DISCONNECTED, transcribe=during),
        )[1]
        == gr.skip()
    )
    assert take.draft == "new draft" and take.transcript("source") == "late"


def test_delayed_confirmation_and_removal(take):
    old = take.run_id
    draft = take.draft
    take.replace(-take.source)
    current = take.run_id
    cb.edit(take, current, "current")
    assert cb.confirm_reference(take, old, draft) == (gr.skip(),) * 6
    assert take.draft == "current" and take.provenance == "edited"

    def clear(x):
        cb.load_source(None, take)
        return {"text": "late"}

    result = cb.analyse_take(
        take.path,
        take,
        "current",
        replace(doubles.DISCONNECTED, transcribe=clear),
    )
    assert result == (gr.skip(),) * 3
    assert take.analysis is take.source is None and not take.pending
    assert not cb.download(take, current, "current")


def test_number_evidence(take):
    pytest.importorskip("jiwer")
    take.analysis.transcribe = {"text": "Six six six six"}
    cb.confirm_reference(take, take.run_id, "6")
    html = evidence.comparison(take)
    with ZipFile(BytesIO(report.build_zip(take)[1])) as archive:
        r = json.loads(archive.read("report.json"))["clips"]["source"]["evaluation"]
    assert r == take.evaluations()["source"]
    assert r["wer"] == 4 and "WER 400.00%" in html
    assert r["number_wer"] == 3 and "Number-normalized WER 300.00%" in html


def test_escape():
    hostile = '<script>alert("x")</script>'
    for op in ["equal", "substitute", "insert", "delete"]:
        html = evidence.alignment(
            [dict(type=op, reference_tokens=[hostile], hypothesis_tokens=[hostile])]
        )
        assert "<script>" not in html and "&lt;script&gt;" in html


@pytest.mark.parametrize(
    ("ref", "hyp", "tag"),
    [
        ("a a b", "a b", "del"),
        ("a b", "", "del"),
        ("a", "a b c", "ins"),
        ("a b", "c d", "mark"),
        ("a b", "a b", ""),
    ],
)
def test_render(take, ref, hyp, tag):
    pytest.importorskip("jiwer")
    take.analysis.transcribe = {"text": hyp}
    take.update_reference(take.run_id, ref, confirm=True)
    r = take.evaluations()["source"]
    html = evidence.card("source", r)
    assert f"{r['wer']:.2%}" in html
    if tag:
        assert f"<{tag}>" in html
    else:
        assert "0.00%" in html and "<mark>" not in html


def inject(take, key):
    modules = Modules(
        transcribe=lambda x: {"text": "test" if key == "A" else "test extra fixture"},
        speaker=doubles.speaker,
        style=doubles.style,
        estimate=doubles.estimate,
        modify=doubles.modify,
        render=lambda x, **kwargs: x * (0.8 if key == "A" else 0.6),
    )
    v = generate(take.source, Settings(room="hall" if key == "A" else "bedroom"), modules)
    take.publish(take.run_id, key, v)
    take.comparisons[key] = Comparison(cosine=0.25, pitch_drift=1.0)


@pytest.mark.parametrize("keys", ["", "A", "AB"])
def test_zip(take, keys):
    if keys:
        pytest.importorskip("jiwer")
    for key in keys:
        inject(take, key)
    take.analysis.warnings.append(ProcessingWarning("style", r"C:\private\secret"))
    take.path = r"C:\private\source.wav"
    name, data = report.build_zip(take)
    assert re.fullmatch(r"PRISM_[0-9a-f]{32}\.zip", name)
    assert name != report.build_zip(take)[0]
    with ZipFile(BytesIO(data)) as z:
        assert set(z.namelist()) == {"source.wav", "report.json", *(k + ".wav" for k in keys)}
        raw = z.read("report.json")
        assert all(x not in raw for x in (b"private", b"vector", b"NaN", b"Infinity"))
        doc = json.loads(raw, parse_constant=pytest.fail)
        assert doc["completeness"] == ["source-only", "partial", "complete"][len(keys)]
        for key, row in doc["clips"].items():
            assert row["evaluation"]["wer"] is None
            if key in doc["missing"]:
                assert row["filename"] is row["sha256"] is row["transcript"] is None
                continue
            wav = z.read(key + ".wav")
            assert sha256(wav).hexdigest() == row["sha256"]
            assert sf.info(BytesIO(wav)).subtype == "FLOAT"
            x, rate = sf.read(BytesIO(wav), dtype="float32")
            assert rate == 16000 and x.tobytes() == take.recording(key)[0].tobytes()
            if key != "source":
                assert row["requested"]["room"] and row["measured"]["room"] is None
                assert row["evaluation"]["disagreement"] == 0.5
            else:
                assert row["evaluation"]["disagreement"] is None


def test_variants(take):
    pytest.importorskip("jiwer")
    for k in "AB":
        inject(take, k)
    assert evidence.comparison(take).count("ASR disagreement") == 2
    take.update_reference(take.run_id, take.draft, confirm=True)
    assert evidence.comparison(take).count("WER 50.00%") == 2
    with ZipFile(BytesIO(report.build_zip(take)[1])) as z:
        doc = json.loads(z.read("report.json"))
        assert doc["clips"]["A"]["evaluation"] == take.evaluations()["A"]
    assert cb.settings_changed(take, take.run_id, "A")[-1] == ""
    assert take.recording("A") == (None, None)
    take.publish(take.run_id, "B", Variant(Settings(), take.source, Analysis()))
    assert take.evaluations()["B"]["mode"] == "unavailable"
    assert take.evaluations()["source"]["wer"] == 0


def test_strict(take):
    take.timings["source"] = float("inf")
    with pytest.raises(ValueError):
        report.build_zip(take)
