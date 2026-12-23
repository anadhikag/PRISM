"""Check the public acoustics boundary without loading weights."""

from inspect import signature

import pytest

from prism.acoustics import api
from tests.contract import doubles


@pytest.mark.parametrize("name", ["estimate", "render"])
def test_acoustics_interface(name, invalid_shape):
    method = getattr(api, name)
    assert signature(method).replace(return_annotation=None).bind(invalid_shape)

    def params(fn):
        return [(p.name, p.kind, p.default) for p in signature(fn).parameters.values()]

    assert params(method) == params(getattr(doubles, name))
    with pytest.raises(ValueError):
        method(invalid_shape)
