"""Deterministic CPU-only fixtures shared by the three suites."""

import numpy as np
import pytest

import config as c


def tone(seconds, rate=c.SAMPLE_RATE):
    return (0.25 * np.sin(2 * np.pi * 220 * np.arange(round(seconds * rate)) / rate)).astype(
        "float32"
    )


@pytest.fixture
def one_second():
    return tone(1)


@pytest.fixture
def five_seconds():
    return tone(5)


@pytest.fixture
def ten_seconds():
    return tone(10)


@pytest.fixture
def stereo_48k():
    return np.stack([tone(5, 48000), tone(5, 48000) * 0.5], axis=1)


@pytest.fixture
def silence():
    return np.zeros(c.SAMPLE_RATE, dtype="float32")


@pytest.fixture
def near_silence():
    return tone(1) * 0.001


@pytest.fixture(params=[np.nan, np.inf, -np.inf])
def nonfinite(request, one_second):
    one_second[12] = request.param
    return one_second


@pytest.fixture(params=[(1, c.SAMPLE_RATE), (c.SAMPLE_RATE, 2), (1, 1, 1), ()])
def invalid_shape(request):
    return np.zeros(request.param, dtype="float32")


@pytest.fixture
def out_of_range():
    return tone(1) * 5


@pytest.fixture
def short():
    return tone(0.99)


@pytest.fixture
def long():
    return tone(21)


@pytest.fixture
def pitched():
    return tone(2)


@pytest.fixture
def seeded_noise():
    return (
        np.random.default_rng(c.DEFAULT_SEED)
        .uniform(-0.1, 0.1, c.SAMPLE_RATE)
        .astype("float32")
    )
