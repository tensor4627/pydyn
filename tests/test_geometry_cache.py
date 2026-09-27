"""Fused snapshot matching must retain the general exact comparator's contract."""
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn.forces.cache import GEOMETRY_FIELDS, InputSnapshot, exact_equal


def geometry():
    return SimpleNamespace(N=3, r=cp.arange(9, dtype=cp.float64).reshape(3, 3),
                           box=cp.eye(3)*10, atomic_number=cp.asarray([31, 7, 31]),
                           pbc=np.ones(3, dtype=bool))


@pytest.mark.parametrize('change', ['r', 'box', 'atomic_number', 'pbc', 'N', 'dtype',
                                  'nan', 'parameters', 'host', 'strided', 'gpu_pbc'])
def test_fused_exact_matches_general_comparator(change):
    state = geometry()
    snapshot = InputSnapshot(state, None, GEOMETRY_FIELDS, (), ('key',))
    assert snapshot.matches(state, None, GEOMETRY_FIELDS, (), ('key',))
    parameters = ('key',)
    if change in ('r', 'box'):
        getattr(state, change)[-1, -1] += 1e-12
    elif change == 'atomic_number': state.atomic_number[-1] = 7
    elif change == 'pbc': state.pbc[-1] = False
    elif change == 'N': state.N = np.int64(3)  # exact scalar types matter too
    elif change == 'dtype': state.r = state.r.astype(cp.float32)
    elif change == 'nan': state.r[-1, -1] = cp.nan
    elif change == 'parameters': parameters = ['key']
    elif change == 'host': state.r = cp.asnumpy(state.r)
    elif change == 'strided': state.r = cp.ascontiguousarray(state.r.T).T
    elif change == 'gpu_pbc': state.pbc = cp.asarray(state.pbc)
    expected = exact_equal(snapshot.values, snapshot._values(state, None, parameters))
    assert snapshot.matches(state, None, GEOMETRY_FIELDS, (), parameters) == expected


def test_fused_cache_current_stream_and_nan_never_hits():
    with cp.cuda.Stream(non_blocking=True) as stream:
        state = geometry()
        snapshot = InputSnapshot(state, None, GEOMETRY_FIELDS, (), ())
        assert snapshot.matches(state, None, GEOMETRY_FIELDS, (), ())
        state.r[-1, 1] += 1e-12
        assert not snapshot.matches(state, None, GEOMETRY_FIELDS, (), ())
        state.box[0, 0] = cp.nan
        snapshot = InputSnapshot(state, None, GEOMETRY_FIELDS, (), ())
        assert not snapshot.matches(state, None, GEOMETRY_FIELDS, (), ())
        stream.synchronize()
