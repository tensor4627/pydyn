"""Exact lifecycle mutation detection, using real CuPy and the old guard oracle."""
from types import SimpleNamespace
import cupy as cp
import numpy as np
import pytest

from pydyn.sampling import PyGASForceModel
from pydyn.sampling.integrations._geometry import geometry_matches
from tools._sampling_geometry_reference import separate_geometry_guard, geometry_path


@pytest.mark.parametrize('layout', ['contiguous', 'strided', 'float32', 'empty'])
@pytest.mark.parametrize('mutation', ['none', 'position', 'cell', 'shape', 'nan', 'infinity'])
def test_guard_matches_reference(layout, mutation):
    dtype = cp.float32 if layout == 'float32' else cp.float64
    r = cp.arange(36, dtype=dtype).reshape(12, 3)
    if layout == 'strided':
        r = r[::2]
    elif layout == 'empty':
        r = r[:0]
    state = SimpleNamespace(r=r, box=cp.eye(3, dtype=dtype) * 20)
    bias = object.__new__(PyGASForceModel)
    bias._remember_geometry(state)
    if mutation == 'position' and state.r.size:
        # Detect a single representable bit change, with no tolerance.
        state.r[0, 0] = cp.nextafter(dtype(0), dtype(1))
    elif mutation == 'cell':
        state.box[-1, -1] += .001
    elif mutation == 'shape':
        state.r = state.r.reshape(-1)
    elif mutation in ('nan', 'infinity'):
        state.box[0, 0] = np.nan if mutation == 'nan' else np.inf
        # array_equal rejects NaN even against itself; infinity matches itself.
        bias._remember_geometry(state)
    try:
        separate_geometry_guard(bias, state)
        expected = True
    except ValueError:
        expected = False
    assert geometry_matches(state, bias._geometry) == expected
    if expected:
        bias._assert_geometry(state)
    else:
        with pytest.raises(ValueError, match='notification'):
            bias._assert_geometry(state)


def test_guard_preserves_snapshot_and_obeys_current_stream(monkeypatch):
    bias = object.__new__(PyGASForceModel)
    state = SimpleNamespace(r=cp.ones((64, 3)), box=cp.eye(3) * 20)
    cp.cuda.Stream.null.synchronize()
    with cp.cuda.Stream(non_blocking=True):
        bias._remember_geometry(state)
        assert not cp.shares_memory(bias._geometry[0], state.r)
        assert not cp.shares_memory(bias._geometry[1], state.box)
        # Normal storage must use the fused route, not two generic comparisons.
        def forbidden(*args, **kwargs):
            raise AssertionError('separate array_equal called')
        monkeypatch.setattr(cp, 'array_equal', forbidden)
        bias._assert_geometry(state)
        state.r[-1, -1] += 1
        with pytest.raises(ValueError, match='notification'):
            bias._assert_geometry(state)
        state.r[-1, -1] -= 1
        bias._assert_geometry(state)
        state.box[0, 2] += 1
        with pytest.raises(ValueError, match='notification'):
            bias._assert_geometry(state)


def test_missing_snapshot_and_reference_context_restore():
    bias = object.__new__(PyGASForceModel)
    bias._geometry = None
    state = SimpleNamespace(r=cp.zeros((1, 3)), box=cp.eye(3))
    with pytest.raises(ValueError, match='notification'):
        bias._assert_geometry(state)
    original = PyGASForceModel._assert_geometry
    with pytest.raises(RuntimeError):
        with geometry_path('separate'):
            assert PyGASForceModel._assert_geometry is separate_geometry_guard
            raise RuntimeError('exercise cleanup')
    assert PyGASForceModel._assert_geometry is original
