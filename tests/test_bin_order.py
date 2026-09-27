"""Stable bin ordering preserves scan order, ownership and current-stream use."""
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.neighbors import _bin_order


@pytest.mark.parametrize('n,bins', [(0,8),(1,1),(31,5),(32,7),(33,12),(127,7),
    (128,3),(129,5),(1023,1),(1024,1),(1025,1),(5000,1),(5000,256)])
def test_exact_stable_order(n,bins):
    with cp.cuda.Stream(non_blocking=True) as stream:
        rng=np.random.default_rng(971)
        ids=cp.asarray(rng.integers(0,bins,n),dtype=cp.int64)
        counts=cp.bincount(ids,minlength=bins) if n else cp.zeros(bins,dtype=cp.int64)
        starts=cp.concatenate((cp.zeros(1,dtype=cp.int64),cp.cumsum(counts)))
        before=[a.copy() for a in (ids,counts,starts)]
        result=_bin_order.ordered_contents(ids,counts,starts)
        cp.testing.assert_array_equal(result,cp.argsort(ids).astype(cp.int32))
        assert result.dtype==cp.int32
        for a,b in zip((ids,counts,starts),before):cp.testing.assert_array_equal(a,b)
        saved=result.copy()
        if n:ids[:]=0
        cp.testing.assert_array_equal(result,saved)
        stream.synchronize()


def test_dense_bin_uses_global_fallback():
    ids=cp.zeros(1025,dtype=cp.int64)
    counts=cp.asarray([1025],dtype=cp.int64)
    starts=cp.asarray([0,1025],dtype=cp.int64)
    with patch.object(_bin_order,'scatter',side_effect=AssertionError('dense scatter')):
        cp.testing.assert_array_equal(_bin_order.ordered_contents(ids,counts,starts),cp.arange(1025,dtype=cp.int32))


def test_supported_bins_do_not_use_global_sort():
    ids=cp.asarray([2,0,2,0,4,2],dtype=cp.int64)
    counts=cp.asarray([2,0,3,0,1],dtype=cp.int64)
    starts=cp.asarray([0,2,2,5,5,6],dtype=cp.int64)
    with patch.object(cp,'argsort',side_effect=AssertionError('global sort')):
        cp.testing.assert_array_equal(_bin_order.ordered_contents(ids,counts,starts),cp.asarray([1,3,0,2,5,4],dtype=cp.int32))


@pytest.mark.parametrize('kind', ['atom_count', 'bin_count'])
def test_unsupported_index_range_uses_global_sort(kind):
    from types import SimpleNamespace
    ids = SimpleNamespace(size=2**30+1) if kind == 'atom_count' else cp.asarray([0],dtype=cp.int64)
    counts = SimpleNamespace(size=2**31) if kind == 'bin_count' else SimpleNamespace(size=1)
    # Dispatch metadata only: never allocate enormous GPU buffers for this guard.
    expected = cp.asarray([0],dtype=cp.int64)
    with patch.object(cp,'argsort',return_value=expected) as fallback:
        cp.testing.assert_array_equal(_bin_order.ordered_contents(ids,counts,None),expected.astype(cp.int32))
        fallback.assert_called_once_with(ids)
