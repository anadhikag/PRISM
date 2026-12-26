from dataclasses import replace

import gradio as gr
import soundfile as sf

import contracts
from prism.content import api
from prism.ui import callbacks as cb
from prism.ui.layout import build
from tests.contract import doubles


def test_real_connection():
    assert cb.CONTENT.transcribe is api.transcribe
    assert any(fn.fn is cb.analyse_take for fn in build().fns.values())


def test_reference_and_sessions(tmp_path, one_second):
    path = tmp_path / "source.wav"
    sf.write(path, one_second, 16000)
    a, b = cb.Take(), cb.Take()
    cb.change_source(path, a)
    modules = replace(doubles.DISCONNECTED, transcribe=lambda x: {"text": "Raw!"})
    raw, draft, _ = cb.analyse_take(path, a, "", modules)
    assert raw == draft == "Raw!"
    assert cb.analyse_take(path, a, "edited", modules)[1] == gr.skip()
    assert a.analysis.transcribe == {"text": "Raw!"}
    assert len(a.analysis.warnings) == 3
    assert b.source is b.analysis is None
    assert cb.change_source(None, a) == (None, "", cb.READY, None, None, "")
    assert a.source is a.analysis is None


def test_replace_during_analysis(tmp_path, one_second):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, one_second, 16000)
    sf.write(b, -one_second, 16000)
    take = cb.Take()
    cb.change_source(a, take)

    def late(x):
        _, draft, _, left, right, raw = cb.change_source(b, take)
        assert draft == raw == "" and left is right is None
        return {"text": "late"}

    result = cb.analyse_take(a, take, "", replace(doubles.DISCONNECTED, transcribe=late))
    assert result == (gr.skip(),) * 3
    assert take.analysis is None and take.path == b
    assert cb.analyse_take(a, take, "") == result
    b.write_bytes(b"broken")
    assert "WAV" in cb.change_source(b, take)[2]
    assert take.source is None


def test_warning(tmp_path, one_second):
    def missing(x):
        raise contracts.MissingWeights("Run python -m prism.content.fetch")

    path = tmp_path / "audio.wav"
    sf.write(path, one_second, 16000)
    take = cb.Take()
    cb.change_source(path, take)
    raw, _, warning = cb.analyse_take(
        path,
        take,
        "",
        replace(doubles.DISCONNECTED, transcribe=missing),
    )
    assert not raw and "prism.content.fetch" in warning
    assert take.analysis.transcribe is None
