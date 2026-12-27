"""Signal checks for render(). Noise here is synthetic and lives only in a temp cache."""

import numpy as np
import pytest
import soundfile as sf

import config
import contracts as ct
from prism.acoustics import api, assets, mix, rir


@pytest.fixture
def noise_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    source = tmp_path / "recordings"
    rng = np.random.default_rng(0)
    for split in assets.NOISE_SETS:
        (source / split).mkdir(parents=True)
        for scene in assets.SCENES:
            sf.write(source / split / f"{scene}.wav", rng.normal(0, 0.05, 24_000), 16_000)
    assets.import_noise(source)
    return source


def test_exact_bypass(five_seconds):
    y = api.render(five_seconds)
    np.testing.assert_array_equal(y, five_seconds)
    assert not np.shares_memory(y, five_seconds)


@pytest.mark.parametrize("room, decay", rir.DECAY_S.items())
def test_wet_length_and_determinism(five_seconds, room, decay):
    before = five_seconds.copy()
    a, b = (api.render(five_seconds, room=room, seed=7) for _ in range(2))
    assert a.size == five_seconds.size + int(np.ceil(16_000 * decay)) - 1
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(five_seconds, before)
    other = api.render(five_seconds, room=room, seed=8)
    assert not np.array_equal(a[five_seconds.size :], other[five_seconds.size :])
    ct.validate_audio(a)


def test_rir_structure():
    h = rir.simulate(0.9, 42)
    direct = h[0]
    assert np.linalg.norm(h) == pytest.approx(1)
    assert h[192] / direct == pytest.approx(0.28) and h[464] / direct == pytest.approx(0.17)
    assert np.linalg.norm(h[480:]) / direct == pytest.approx(0.45)
    assert not h[1:192].any() and not h[193:464].any()


@pytest.mark.parametrize("snr", [5.0, 15.0, 30.0])
def test_snr_before_limiting(seeded_noise, snr):
    wet = mix.convolve(seeded_noise, rir.room_ir("bedroom", 1))
    track = np.random.default_rng(3).normal(0, 0.2, 5_000)
    mixed = mix.add_noise(wet, mix.segment(track, wet.size, 1), snr, seeded_noise.size)
    head = slice(seeded_noise.size)
    achieved = 10 * np.log10(np.mean(wet[head] ** 2) / np.mean((mixed - wet)[head] ** 2))
    assert achieved == pytest.approx(snr, abs=0.25)


def test_noise_excerpt_independent_of_room_length():
    """The same seed starts at the same point in the track, whatever length a room needs."""
    track = np.random.default_rng(0).normal(0, 0.2, 200_000)
    short = mix.segment(track, 5_600, 7)
    long = mix.segment(track, 38_400, 7)
    np.testing.assert_array_equal(short, long[: short.size])


def test_looping():
    track = np.ones(4_000)
    out = mix.segment(track, 20_000, 1)
    assert out.size == 20_000
    np.testing.assert_allclose(out, 1)  # crossfade keeps constant level
    with pytest.raises(ValueError):
        mix.segment(np.ones(100), 20_000, 1)


def test_limit_and_silent_noise(one_second):
    y = api.render(one_second * 4, room="cathedral")
    assert np.isfinite(y).all() and np.abs(y).max() <= 1
    with pytest.raises(ValueError):
        mix.add_noise(np.ones(10), np.zeros(10), 15, 10)


def test_noise(noise_cache, five_seconds):
    traffic = api.render(five_seconds, room="bedroom", noise="traffic")
    forest = api.render(five_seconds, room="bedroom", noise="forest")
    assert traffic.size == forest.size and not np.array_equal(traffic, forest)
    np.testing.assert_array_equal(
        traffic, api.render(five_seconds, room="bedroom", noise="traffic")
    )


def test_missing_and_tampered_noise(tmp_path, monkeypatch, noise_cache, one_second):
    (assets.cache() / "noise/render/traffic.wav").write_bytes(b"changed")
    assets.load_noise.cache_clear()
    with pytest.raises(ct.MissingWeights):
        api.render(one_second, noise="traffic")
    monkeypatch.setattr(config, "CACHE", tmp_path / "empty")
    with pytest.raises(ct.MissingWeights):
        api.render(one_second, noise="forest")


def test_rejects(noise_cache, ten_seconds):
    with pytest.raises(ValueError):
        api.render(ten_seconds, room="cave")
    with pytest.raises(ValueError):
        api.render(np.zeros(19 * 16_000, dtype=np.float32), room="cathedral")
    (noise_cache / "val/forest.wav").unlink()
    with pytest.raises(ValueError):
        assets.import_noise(noise_cache)


def test_loop_prefix_and_seam():
    # A ramp has a unit discontinuity if the physical file wraps without fading.
    track = np.linspace(0, 1, 4000)
    original = track.copy()
    out = mix.segment(track, 20000, 42)
    for length in (1, 3199, 3200, 3600, 3999, 4000, 4001, 7200, 10401, 20000):
        np.testing.assert_array_equal(mix.segment(track, length, 42), out[:length])
    assert not np.array_equal(out, mix.segment(track, len(out), 43))
    assert np.abs(np.diff(out)).max() < 0.003
    np.testing.assert_array_equal(track, original)


def test_long_track_keeps_seeded_cut():
    track = np.arange(config.PROCESSED_MAX_S * config.SAMPLE_RATE + 1)
    start = np.random.default_rng(42).integers(track.size)
    np.testing.assert_array_equal(mix.segment(track, 16000, 42), track[start : start + 16000])
