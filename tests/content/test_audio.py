import numpy as np
import pytest
import soundfile as sf

from prism.content.audio import load_wav


@pytest.mark.parametrize(
    "rate,channels,seconds,subtype",
    [
        (8000, 2, 1, "PCM_16"),
        (48000, 2, 5, "PCM_16"),
        (44100, 1, 1, "PCM_24"),
        (44100, 2, 10, "PCM_32"),
        (16000, 1, 1, "FLOAT"),
        (16000, 3, 10, "DOUBLE"),
    ],
)
def test_wav(tmp_path, rate, channels, seconds, subtype):
    path = tmp_path / "sample.wav"
    data = np.full((rate * seconds, channels), 0.25)
    data[:, 0] = 0.0625
    sf.write(path, data, rate, subtype=subtype)
    before = path.read_bytes()
    x = load_wav(path)
    assert x.shape == (16000 * seconds,) and x.flags.c_contiguous and x.dtype == np.float32
    np.testing.assert_allclose(x[40:-40], data[0].mean(), atol=0.0003)
    assert path.read_bytes() == before


@pytest.mark.parametrize("peak", [0.0023, 0.25, 1, 2])
def test_peak(tmp_path, peak):
    path = tmp_path / "a.wav"
    sf.write(path, np.tile([-peak, peak / 2], 8000), 16000, subtype="FLOAT")
    np.testing.assert_allclose(load_wav(path)[:2], np.array([-1, 0.5]) * min(peak, 1))


@pytest.mark.parametrize(
    "value,size",
    [
        (0, 16000),
        (0.001, 16000),
        (0.00177, 16000),
        (np.nan, 16000),
        (np.inf, 16000),
        (0.2, 0),
        (0.2, 15999),
        (0.2, 160001),
        (0.2, 176000),
    ],
)
def test_reject(tmp_path, value, size):
    path = tmp_path / "a.wav"
    sf.write(path, np.full(size, value, dtype=float), 16000, subtype="FLOAT")
    with pytest.raises(ValueError):
        load_wav(path)


def test_downmix_and_threshold(tmp_path, one_second):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack((one_second, -one_second)), 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="below -55 dBFS"):
        load_wav(path)
    x = np.full(16000, 10 ** (-54.999 / 20), dtype=np.float32)
    sf.write(path, x, 16000, subtype="FLOAT")
    np.testing.assert_array_equal(load_wav(path), x)
    sf.write(path, x, 16000, format="FLAC")
    with pytest.raises(ValueError, match="Choose a WAV"):
        load_wav(path)


@pytest.mark.parametrize("kind", ["corrupt", "rate", "truncated"])
def test_bad_file(tmp_path, kind, one_second):
    one_second = np.tile(one_second, 2)
    path = tmp_path / "bad.wav"
    sf.write(path, one_second, 16000)
    data = bytearray(path.read_bytes())
    data[24:28] = bytes(4) if kind == "rate" else data[24:28]
    path.write_bytes({"corrupt": b"invalid", "rate": data, "truncated": data[:-100]}[kind])
    with pytest.raises(ValueError):
        load_wav(path)
