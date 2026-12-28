import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import contracts
from prism.content import api, fetch


@pytest.fixture
def model(monkeypatch, tmp_path):
    factory = Mock()
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "verified_model", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=factory))
    return factory


def test_decode(model, tmp_path, one_second):
    x = np.tile(one_second, 12)
    before = x.copy()
    done = []

    def segments():
        for text in (" Hello,  ", " ", "World! "):
            yield SimpleNamespace(text=text)
        done.append(True)

    decode = model.return_value.transcribe
    decode.side_effect = [(segments(), None), (iter(()), None)]
    model.assert_not_called()
    assert api.transcribe(x) == {"text": "Hello, World!"}
    assert done
    decode.assert_called_once_with(
        x,
        language="en",
        beam_size=1,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    np.testing.assert_array_equal(x, before)
    assert api.transcribe(x) == {"text": ""}
    model.assert_called_once_with(
        str(tmp_path),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        num_workers=1,
        local_files_only=True,
    )


def test_concurrent_retry(model):
    ready = object()
    model.side_effect = [RuntimeError("load failed"), ready]
    with pytest.raises(RuntimeError, match="load failed"):
        api.get_model()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: api.get_model(), range(16)))
    assert all(result is ready for result in results)
    assert model.call_count == 2


def test_cache(monkeypatch, tmp_path, one_second):
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(fetch, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(fetch, "SHA256", {"model.bin": sha256(b"valid").hexdigest()})
    download = Mock(side_effect=[BytesIO(b"bad"), BytesIO(b"valid"), BytesIO(b"valid")])
    monkeypatch.setattr(fetch, "urlopen", download)
    with pytest.raises(contracts.MissingWeights, match="python -m prism.content.fetch"):
        api.transcribe(one_second)
    download.assert_not_called()
    with pytest.raises(RuntimeError, match="SHA-256"):
        fetch.fetch()
    assert not (tmp_path / "model.bin").exists()
    fetch.fetch()
    fetch.fetch()
    assert download.call_count == 2
    (tmp_path / "model.bin").write_bytes(b"corrupt")
    with pytest.raises(contracts.MissingWeights):
        fetch.verified_model()
    fetch.fetch()
    assert fetch.verified_model() == tmp_path


def test_validate_before_loading(model, long, one_second):
    for x in (
        np.empty(0, dtype=np.float32),
        np.zeros(320001, dtype=np.float32),
        long,
        long[:320001],
        one_second[::2],
        one_second.astype(float),
        np.full_like(one_second, np.inf),
        one_second * 8,
    ):
        with pytest.raises(ValueError):
            api.transcribe(x)
    model.assert_not_called()


def test_import_offline():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
def block(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
        raise AssertionError(event)
sys.addaudithook(block)
from prism.content import api, smoke
assert api._model is None and "faster_whisper" not in sys.modules
""",
        ],
        check=True,
        timeout=60,
    )
