import numpy as np
import pytest

from prism.acoustics import controlled as c
from prism.acoustics import train


def test_shared_noise_and_room_seeds(tmp_path):
    rows = train.plan([dict(path=tmp_path / "x", speaker="1", split="train")], tmp_path, None)
    for row in rows:
        row.update(noise_seed=c.noise_seed("train", "x"), noise_id="train/forest", snr_db=15)
    assert len({r["rir_seed"] for r in rows}) == 4
    x = np.random.default_rng(9).normal(0, 0.01, 48000)
    tracks = {"train/forest": np.random.default_rng(3).normal(size=16000)}
    quiet = list(c.fixtures(x, rows, tracks, ("quiet", None)))
    for snr in (5, 15, 30):
        noisy = list(c.fixtures(x, rows, tracks, ("forest", snr)))
        for (_, y), (_, w) in zip(noisy, quiet, strict=True):
            assert len(y) == len(x)
            residual = y - w
            assert (
                abs(20 * np.log10(np.linalg.norm(w) / np.linalg.norm(residual)) - snr) < 0.001
            )
            normalized = residual / residual.std()
            if snr == 5 and w is quiet[0][1]:
                reference = normalized
            np.testing.assert_allclose(normalized, reference, atol=3e-5)


def test_isolation():
    assert c.VAL.isdisjoint(c.TEST)
    assert len({c.noise_seed(s, "x") for s in train.SPEAKERS}) == 3
    assert c.noise_seed("val", "x") != c.noise_seed("val", "y")
    base = dict(
        manifest="a", noise="b", conditions=c.GRID, sources={"rir.py": "1", "features.py": "2"}
    )
    for k in base:
        assert c.fingerprint(base) != c.fingerprint({**base, k: "changed"})
    rows = [
        dict(split=s, speaker=s, source=s, rir_seed=s, noise_sha256="shared")
        for s in train.SPEAKERS
    ]
    with pytest.raises(ValueError, match="noise_sha256"):
        train.check_disjoint(rows)
