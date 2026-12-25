"""Day 4 M3 gate on synthetic audio: tails, equal-length crops and noise restoration."""

import numpy as np
import soundfile as sf

import config
import pipeline as p
from prism.acoustics import api, assets


def test_room_gate(tmp_path, monkeypatch, five_seconds):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    rng = np.random.default_rng(1)
    for split in assets.NOISE_SETS:
        (tmp_path / split).mkdir()
        for scene in assets.SCENES:
            sf.write(tmp_path / split / f"{scene}.wav", rng.normal(0, 0.05, 160_000), 16_000)
    assets.import_noise(tmp_path)
    modules = p.Modules(None, None, None, None, None, api.render)

    def run(**settings):
        return p.generate(five_seconds, p.Settings(**settings), modules).audio

    bedroom, cathedral = run(room="bedroom"), run(room="cathedral")
    assert bedroom.size - five_seconds.size == 5600 - 1
    assert cathedral.size - five_seconds.size == 38400 - 1
    assert bedroom[: five_seconds.size].size == cathedral[: five_seconds.size].size
    traffic = run(room="bedroom", noise="traffic")
    forest = run(room="bedroom", noise="forest")
    assert not np.array_equal(traffic, forest)
    np.testing.assert_array_equal(run(room="bedroom", noise="none"), bedroom)
