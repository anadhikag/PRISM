"""Offline checks for partial or damaged installations."""

import hashlib
import io

import pytest

import config as c
from prism.voice import fetch


def test_hash_before_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "CACHE", tmp_path)
    monkeypatch.setattr(fetch, "SHA256", hashlib.sha256(b"verified").hexdigest())
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: io.BytesIO(b"partial"))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch.fetch_ecapa()
    assert not (c.model_cache("voice") / fetch.MODEL / fetch.WEIGHT).exists()
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: io.BytesIO(b"verified"))
    target = fetch.fetch_ecapa()
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: pytest.fail("downloaded twice"))
    assert fetch.fetch_ecapa() == target


def test_incomplete_style_install(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "CACHE", tmp_path)
    with pytest.raises(FileNotFoundError):
        fetch.install_style(tmp_path)
    assert not (c.model_cache("voice") / "style").exists()
