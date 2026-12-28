"""Member 2 • Pitch and prosody tests."""

import numpy as np
import pytest

import config as c


@pytest.fixture
def world():
    return pytest.importorskip("pyworld")


def _make_voiced(duration_s: float = 2.0, f0: float = 120.0) -> np.ndarray:
    """Create a voiced speech-like signal."""
    t = np.arange(int(duration_s * c.SAMPLE_RATE)) / c.SAMPLE_RATE
    signal = (
        0.3 * np.sin(2 * np.pi * f0 * t)
        + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
    ).astype(np.float32)
    return signal


def _make_unvoiced(duration_s: float = 2.0) -> np.ndarray:
    """Create an unvoiced (noise-like) signal."""
    return (
        np.random.default_rng(1)
        .uniform(-0.1, 0.1, int(duration_s * c.SAMPLE_RATE))
        .astype(np.float32)
    )


# ---------------------------------------------------------------------------
# Unmarked tests: interface, validation, zero-semitone bypass
# ---------------------------------------------------------------------------


def test_style_interface(invalid_shape):
    from inspect import signature

    from prism.voice import api

    method = api.style
    assert signature(method).replace(return_annotation=None).bind(invalid_shape)
    with pytest.raises(ValueError):
        method(invalid_shape)


def test_modify_interface(invalid_shape):
    from inspect import signature

    from prism.voice import api

    method = api.modify
    assert signature(method).replace(return_annotation=None).bind(invalid_shape, semitones=0.0)
    with pytest.raises(ValueError):
        method(invalid_shape, semitones=0.0)


def test_modify_pitch_out_of_range_raises(pitched):
    from prism.voice import api

    with pytest.raises(ValueError):
        api.modify(pitched, semitones=5.0)
    with pytest.raises(ValueError):
        api.modify(pitched, semitones=-5.0)


def test_modify_zero_is_bit_identical(pitched):
    """Zero semitones must return bit-identical output."""
    from prism.voice import api

    y = api.modify(pitched, semitones=0.0)
    assert np.array_equal(pitched, y)
    assert not np.shares_memory(pitched, y)


def test_modify_output_length_preserved(pitched, world):
    """Output length must equal input length."""
    from prism.voice import api

    for semitones in (-2.0, 2.0):
        y = api.modify(pitched, semitones=semitones)
        assert y.shape == pitched.shape
        assert y.dtype == np.float32
        assert y.flags.c_contiguous
        assert np.isfinite(y).all()
        assert np.abs(y).max() <= 1.0


def test_style_output_contract(pitched, monkeypatch, tmp_path, world):
    """style() must return the correct keys and types."""
    from prism.voice import api

    monkeypatch.setattr(c, "CACHE", tmp_path)
    monkeypatch.setattr(api, "_style_model", None)
    before = pitched.copy()
    result = api.style(pitched)
    np.testing.assert_array_equal(pitched, before)
    assert result["f0_hz"] == pytest.approx(220, abs=2)
    assert set(result.keys()) == {"f0_hz", "rms_dbfs", "duration_s", "pitch_track", "emotion"}
    assert result["emotion"] is None
    assert isinstance(result["duration_s"], float)
    assert result["duration_s"] > 0
    assert isinstance(result["rms_dbfs"], float)
    assert np.isfinite(result["rms_dbfs"])
    expected_len = round(result["duration_s"] * 1000 / c.HOP_MS)
    assert abs(len(result["pitch_track"]) - expected_len) <= 1


# ---------------------------------------------------------------------------
# WORLD tests (no prepared model needed)
# ---------------------------------------------------------------------------


def test_modify_plus_2_semitones_shifts_f0(world):
    """+2 semitones should move median F0 by 2 ± 0.5 semitones."""

    from prism.voice import api

    x = _make_voiced(duration_s=2.0, f0=120.0)
    y = api.modify(x, semitones=2.0)

    f0_x, t_x = world.dio(x.astype(np.float64), fs=16000, frame_period=10.0)
    f0_x = world.stonemask(x.astype(np.float64), f0_x, t_x, fs=16000)
    f0_y, t_y = world.dio(y.astype(np.float64), fs=16000, frame_period=10.0)
    f0_y = world.stonemask(y.astype(np.float64), f0_y, t_y, fs=16000)

    voiced_x = f0_x[f0_x > 0]
    voiced_y = f0_y[f0_y > 0]
    assert len(voiced_x) > 0 and len(voiced_y) > 0

    median_x = float(np.median(voiced_x))
    median_y = float(np.median(voiced_y))

    # Semitone shift = 12 * log2(f0_y / f0_x)
    shift_semitones = 12.0 * np.log2(median_y / median_x)
    assert abs(shift_semitones - 2.0) <= 0.5, f"Shift was {shift_semitones:.2f} semitones"


def test_modify_minus_2_semitones_shifts_f0(world):
    """-2 semitones should move median F0 down by 2 ± 0.5 semitones."""

    from prism.voice import api

    x = _make_voiced(duration_s=2.0, f0=150.0)
    y = api.modify(x, semitones=-2.0)

    f0_x, t_x = world.dio(x.astype(np.float64), fs=16000, frame_period=10.0)
    f0_x = world.stonemask(x.astype(np.float64), f0_x, t_x, fs=16000)
    f0_y, t_y = world.dio(y.astype(np.float64), fs=16000, frame_period=10.0)
    f0_y = world.stonemask(y.astype(np.float64), f0_y, t_y, fs=16000)

    voiced_x = f0_x[f0_x > 0]
    voiced_y = f0_y[f0_y > 0]
    assert len(voiced_x) > 0 and len(voiced_y) > 0

    median_x = float(np.median(voiced_x))
    median_y = float(np.median(voiced_y))

    shift_semitones = 12.0 * np.log2(median_y / median_x)
    assert abs(shift_semitones - (-2.0)) <= 0.5, f"Shift was {shift_semitones:.2f} semitones"


def test_modify_no_voiced_frames_safe(world):
    """Unvoiced audio: modify should not crash, output remains valid."""
    from prism.voice import api

    x = _make_unvoiced(duration_s=2.0)
    y = api.modify(x, semitones=2.0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.abs(y).max() <= 1.0


def test_style_pitch_track_length(pitched, world):
    """Pitch track length must match duration * 1000 / HOP_MS."""

    from prism.voice import api

    result = api.style(pitched)
    expected = round(len(pitched) / c.SAMPLE_RATE * 1000 / c.HOP_MS)
    assert abs(len(result["pitch_track"]) - expected) <= 1


def test_modify_peak_limit(pitched, world):
    """Output must be within [-1, 1] after pitch modification."""
    from prism.voice import api

    for semitones in (-3.0, -2.0, 2.0, 3.0):
        y = api.modify(pitched, semitones=semitones)
        assert np.abs(y).max() <= 1.0 + 1e-6


def test_modify_does_not_mutate_input(pitched, world):
    """modify must not change the input array in place."""
    from prism.voice import api

    before = pitched.copy()
    api.modify(pitched, semitones=2.0)
    assert np.array_equal(pitched, before)


def test_no_resynthesis_for_silence(silence, monkeypatch, world):

    from prism.voice.api import modify, style

    monkeypatch.setattr(world, "synthesize", lambda *a, **kw: pytest.fail("resynthesized"))
    measured = style(silence)
    assert measured["f0_hz"] is None
    assert all(v is None for v in measured["pitch_track"])
    assert np.array_equal(modify(silence, semitones=-2), silence)


def test_common_gain(monkeypatch, pitched):
    from prism.voice import api

    raw = np.resize([2.0, -1.0, 0.5], pitched.shape)
    monkeypatch.setattr(api.prosody, "modify_pitch", lambda *a: raw.copy())
    np.testing.assert_array_equal(api.modify(pitched, semitones=1), raw / 2)
