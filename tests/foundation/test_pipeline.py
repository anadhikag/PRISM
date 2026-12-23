from dataclasses import replace

import numpy as np
import pytest

import config
import contracts as ct
import pipeline as p
from tests.contract import doubles as d

FAKES = p.Modules(d.transcribe, d.speaker, d.style, d.estimate, d.modify, d.render)


def test_order(one_second):
    calls = []
    before = one_second.copy()

    def trace(fn):
        def call(x, **kwargs):
            assert not x.flags.writeable
            calls.append((fn.__name__, kwargs))
            return fn(x, **kwargs)

        return call

    modules = p.Modules(**{k: trace(v) for k, v in vars(FAKES).items()})
    p.analyse(one_second, modules)
    for room in ("bedroom", "cathedral"):
        output = p.generate(one_second, p.Settings(room=room, semitones=1), modules)
        assert output.measured.estimate["room"] is None
        assert output.requested.room == room
        assert not np.shares_memory(output.audio, one_second)
    stages = ["transcribe", "speaker", "style", "estimate"]
    assert [name for name, _ in calls] == stages + 2 * (["modify", "render"] + stages)
    assert calls[5][1]["room"] == "bedroom"
    np.testing.assert_array_equal(before, one_second)
    assert one_second.flags.writeable


def test_partial(one_second):
    def missing(x):
        raise ct.MissingWeights("install model")

    def pending(x, **kwargs):
        raise NotImplementedError("pending")

    modules = replace(FAKES, speaker=None, style=missing, estimate=pending, modify=pending)
    result = p.analyse(one_second, modules)
    assert result.transcribe and len(result.warnings) == 3 and result.style is None
    assert p.generate(one_second, p.Settings(semitones=1), modules).audio is None
    assert p.generate(one_second, p.Settings(room="hall"), modules).audio is not None

    def broken(x):
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError, match="unexpected"):
        p.analyse(one_second, replace(modules, speaker=broken))


def test_sessions(one_second):
    a, b = p.Session(), p.Session()
    a.replace(one_second)
    token = a.run_id
    result = p.generate(a.source, p.Settings(), FAKES)
    assert a.publish(token, "A", result)
    assert not b.variants and b.source is None
    a.replace()
    assert not a.publish(token, "B", result) and not a.variants and a.source is None


def test_scoring():
    p.validate_comparison(p.Settings(), p.Settings(room="hall"))
    with pytest.raises(ValueError):
        p.validate_comparison(p.Settings(), p.Settings(room="hall", noise="forest"))


def test_paths():
    assert config.ROOT.is_absolute()
    for m in config.MODULES:
        assert config.model_cache(m) == config.ROOT / ".cache" / m
        assert (config.REPORTS / m).is_dir()
    with pytest.raises(ValueError):
        config.model_cache("../")
