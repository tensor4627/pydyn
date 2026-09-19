"""Canonical row sorting retains all signed periodic images and empty rows."""
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest

from pydyn.neighbors._candidate_sort import sort_candidate_rows
from tools._neighbor_sort_reference import global_candidate_sort


@pytest.mark.parametrize('counts', [
    [0, 0, 0], [1], [0, 1, 0, 7, 0], [127, 128, 129],
    [255, 256, 257], [511, 512, 513], [0, 1024, 1], [0, 1025, 2]])
def test_rows_match_global_sort(counts):
    rng = np.random.default_rng(210)
    n = len(counts)
    i = cp.asarray(np.repeat(np.arange(n, dtype=np.int32), counts))
    j = cp.asarray(rng.integers(0, n, size=int(i.size), dtype=np.int32))
    # Exercise signed int64 ordering beyond exact float64 integer precision.
    shifts = rng.integers(-3, 4, size=(int(i.size), 3), dtype=np.int64)
    shifts *= 2**54
    images = cp.asarray(shifts)
    expected = global_candidate_sort(i.copy(), j.copy(), images.copy(), n, max(counts))
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        actual = sort_candidate_rows(i, j, images, n, max(counts))
        stream.synchronize()
    for a, b in zip(actual[:3], expected[:3]):
        cp.testing.assert_array_equal(a, b)
    if max(counts) <= 1024:
        cp.testing.assert_array_equal(actual[3], cp.asarray(np.r_[0, np.cumsum(counts)]))
    else:
        assert actual[3] is None


def test_distinct_images_and_equal_keys_are_not_deduplicated():
    i = cp.zeros(5, dtype=cp.int32)
    j = cp.ones(5, dtype=cp.int32)
    images = cp.asarray([[1,0,0], [-1,0,0], [0,0,0], [0,0,0], [0,-1,1]], dtype=cp.int64)
    expected = global_candidate_sort(i.copy(), j.copy(), images.copy(), 2, 5)
    with patch.object(cp, 'lexsort', side_effect=AssertionError('global sort on bounded rows')):
        actual = sort_candidate_rows(i, j, images, 2, 5)
    assert len(actual[0]) == 5
    for a,b in zip(actual[:3], expected[:3]):
        cp.testing.assert_array_equal(a,b)
