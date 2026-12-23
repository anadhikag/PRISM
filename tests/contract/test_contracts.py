import json

import numpy as np
import pytest

import contracts as ct
from tests.contract import doubles as d


def test_sources(one_second, five_seconds, ten_seconds, pitched, seeded_noise):
    for x in (one_second, five_seconds, ten_seconds, pitched, seeded_noise):
        ct.validate_audio(x, source=True)
    for n in (12, 20):
        x = np.tile(one_second, n)
        ct.validate_audio(x)
        with pytest.raises(ValueError):
            ct.validate_audio(x, source=True)


def test_bad_audio(
    one_second,
    stereo_48k,
    invalid_shape,
    nonfinite,
    long,
    short,
    silence,
    near_silence,
    out_of_range,
):
    for x in (
        stereo_48k,
        invalid_shape,
        nonfinite,
        long,
        out_of_range,
        one_second.astype(float),
        one_second[::2],
        [],
    ):
        with pytest.raises(ValueError):
            ct.validate_audio(x)
    for x in (short, silence, near_silence):
        with pytest.raises(ValueError):
            ct.validate_audio(x, source=True)
    with pytest.raises(ValueError):
        ct.validate_audio(one_second, sample_rate=48000)


@pytest.mark.parametrize(
    "args",
    [
        ("short", "none", 15, 1),
        ("dry", "quiet", 10, 1),
        ("dry", "traffic", 4, 42),
        ("hall", "forest", 31, 42),
        ("dry", "none", 15, True),
        ("dry", "none", np.nan, 42),
    ],
)
def test_settings(args):
    with pytest.raises(ValueError):
        ct.validate_render(*args)


def test_ranges():
    for room in ct.ROOMS:
        for noise in ct.NOISES:
            for snr in (5, 30):
                ct.validate_render(room, noise, snr, -1)
    for p in (-3, 3):
        ct.validate_pitch(p)
    for p in (-3.1, 3.1, np.nan, True, "2"):
        with pytest.raises(ValueError):
            ct.validate_pitch(p)


def test_results(one_second):
    for fn in (d.transcribe, d.speaker, d.estimate, d.style):
        record = fn(one_second)
        ct.validate_result(fn.__name__, record)
        if fn != d.speaker:
            json.dumps(record, allow_nan=False)
        with pytest.raises(ValueError):
            ct.validate_result(fn.__name__, dict(record, extra=None))
    for fn, key, value in [
        (d.style, "pitch_track", [None]),
        (d.style, "f0_hz", 0.0),
        (d.style, "emotion", "calm"),
        (d.estimate, "room", "hall"),
        (d.estimate, "scene", "none"),
        (d.estimate, "snr_db", np.float64(1)),
        (d.transcribe, "text", None),
    ]:
        with pytest.raises(ValueError):
            ct.validate_result(fn.__name__, {**fn(one_second), key: value})


def test_embedding(one_second):
    unit = d.speaker(one_second)["vector"]
    for v in (unit[:-1], unit * 2, unit.astype(float), unit * np.nan, unit[:, None]):
        with pytest.raises(ValueError):
            ct.validate_vector(v)


def test_json():
    for v in (1, 1.0, True, None, "ok"):
        ct.validate_scalar(v)
    for v in (np.inf, np.nan, np.float64(2), np.int64(1), {}):
        with pytest.raises(ValueError):
            ct.validate_scalar(v)
