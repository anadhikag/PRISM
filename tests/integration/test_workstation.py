"""Regression checks for the Gradio workstation, with synthetic speech only."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import gradio as gr
import soundfile as sf

import app
from prism.content import report
from prism.ui import callbacks as cb
from prism.ui import components, evidence, layout
from tests.integration.test_application import ops, ready, submit


def test_private_launch(monkeypatch):
    options = {}
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: options.update(kwargs))
    app.main()
    assert options["run_history"] is False
    assert options["share"] is False


def test_reference_event_and_prerequisites():
    demo = layout.build()
    edit = next(fn for fn in demo.fns.values() if fn.fn is cb.edit)
    assert edit.targets[0][1] == "change"
    assert edit.trigger_mode == "always_last"
    actions = [
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Button) and b.value in ("Analyse", "Generate variants")
    ]
    assert len(actions) == 2 and not any(b.interactive for b in actions)


def test_reference_sync_and_clear(one_second):
    t = ready(one_second)
    run = t.run_id
    raw = t.transcript("source")
    cb.edit(t, run, t.draft)
    assert t.provenance == "asr"
    for text in ("", "   ", "\n"):
        assert not cb.edit(t, run, text)[2]["interactive"]
    assert cb.edit(t, run, "one\ntwo")[2]["interactive"]
    assert t.provenance == "edited"
    cb.confirm_reference(t, run, t.draft)
    cb.edit(t, run, t.draft)
    assert t.provenance == "confirmed" and t.transcript("source") == raw
    cb.load_source(None, t)
    assert t.analysis is t.source is None and not t.draft and not t.jobs
    t.replace(one_second)
    cb.edit(t, run, "stale")
    cb.confirm_reference(t, run, "stale")
    assert not t.draft and t.provenance == "none"


def test_named_players_match_export(tmp_path, monkeypatch, one_second):
    monkeypatch.setattr(cb, "get_upload_folder", lambda: str(tmp_path))
    t = ready(one_second)
    source = cb.playback(t.source, "source")
    a, b, *_ = cb.finish(t, submit(t), ops)
    with ZipFile(BytesIO(report.build_zip(t)[1])) as archive:
        for path, name, key in (
            (source, "source", "source"),
            (a, "variant-a", "A"),
            (b, "variant-b", "B"),
        ):
            assert Path(path).name == f"prism-{name}.wav"
            audio, rate = sf.read(path, dtype="float32")
            exported, hz = sf.read(BytesIO(archive.read(key + ".wav")), dtype="float32")
            assert rate == hz == 16000 and audio.tobytes() == exported.tobytes()


def test_contextual_limits(one_second):
    speaker, style, room = evidence.factors(ready(one_second).analysis)
    assert "does not verify identity" in speaker
    assert "acted speech" in style and "angry" in style
    assert "simulated rooms" in room
    assert "Target SNR" in components.snr_state("traffic")["label"]
    assert not components.snr_state("none")["interactive"]
