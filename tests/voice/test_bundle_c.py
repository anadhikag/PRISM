import pytest

import config
from prism.voice import api
from prism.voice import emotion_bundle as b


def test_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.delenv("PRISM_STYLE", raising=False)
    assert b.metadata() == dict(
        checkpoint="style_encoder_lambda0.0.pt",
        seed=42,
        revision="recovery-v2",
        sha256="e6f68b27fee21d65b4659f4ee3b6dc9d03aa5aa69c0300c6780092ae0a0f2602",
        **{"lambda": 0.0},
    )
    assert b.selection()[0].name == b.FOLDER
    monkeypatch.setenv("PRISM_STYLE", "recovery-v2-paired")
    assert b.metadata()["lambda"] == 0.1
    monkeypatch.setenv("PRISM_STYLE", "historical")
    assert b.selection()[0].name == "style"
    assert b.metadata()["revision"] == "historical"
    monkeypatch.setenv("PRISM_STYLE", "typo")
    with pytest.raises(ValueError):
        b.selection()


def test_missing_and_corrupt(monkeypatch, tmp_path, one_second):
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.setenv("PRISM_STYLE", "recovery-v2")
    folder = b.selection()[0]
    old = folder.parent / "style" / "style_encoder_lambda0.1.pt"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"preserve")
    monkeypatch.setattr(api.prosody, "pitch", lambda x: (x[:1].astype(float), None))
    result = api.style(one_second)
    assert result["emotion"] is None and result["duration_s"] == 1
    with pytest.raises(ValueError, match="SHA-256"):
        b.install(old)
    assert old.read_bytes() == b"preserve"
    folder.mkdir()
    (folder / b.metadata()["checkpoint"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        api.style(one_second)
    with pytest.raises(FileExistsError):
        b.install(old)
