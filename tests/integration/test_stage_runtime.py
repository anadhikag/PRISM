import hashlib

import pytest

from prism.content import fetch
from prism.voice import emotion_bundle
from prism.voice import fetch as speaker
from scripts.release.stage_runtime import STYLE, pins, stage, verify


def test_runtime_selection():
    required, optional = pins()
    assert len(required) == 13
    for name, digest in fetch.BASE_SHA256.items():
        assert required[f"content/{fetch.BASE_REVISION}/{name}"] == digest
    assert required[f"voice/{speaker.MODEL}/{speaker.WEIGHT}"] == speaker.SHA256
    for name, digest in emotion_bundle.RECOVERY.items():
        selected = optional if "lambda0.1" in name else required
        assert selected[STYLE + name] == digest
    assert not any("voice/style/" in name or "controlled" in name for name in required)


def test_stage(tmp_path):
    source, target = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    digest = hashlib.sha256(b"safe").hexdigest()
    required, extras = {"model": digest}, {"paired": digest}
    for name in required | extras:
        (source / name).write_bytes(b"safe")
    assert stage(source, target, required, extras) == {"model": 4}
    assert (source / "paired").exists() and not (target / "paired").exists()
    with pytest.raises(FileExistsError):
        stage(source, target, required, extras)
    (target / "model").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(target, required)


@pytest.mark.parametrize("name", ["Model", "secret", "model", None])
def test_reject_invalid_source(tmp_path, name):
    source = tmp_path / "source"
    source.mkdir()
    if name:
        (source / name).write_bytes(b"bad" if name == "model" else b"safe")
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        stage(source, target, {"model": hashlib.sha256(b"safe").hexdigest()}, {})
    assert not target.exists()
