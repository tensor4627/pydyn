"""Exact status reduction covers every element and preserves numeric equality."""
import cupy as cp
import numpy as np
import pytest
from pydyn._geometry_equal import contiguous_geometry_equal


@pytest.mark.parametrize('n', [0, 1, 85, 86, 257, 27648])
@pytest.mark.parametrize('dtype', [None, 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'])
def test_status_every_field_and_reinitialization(n, dtype):
    with cp.cuda.Stream(non_blocking=True) as stream:
        r=cp.arange(3*n, dtype=cp.float64).reshape(n,3); old=r.copy()
        box=cp.eye(3); old_box=box.copy()
        z=None if dtype is None else cp.full(n, np.iinfo(dtype).max, dtype=dtype)
        old_z=None if z is None else z.copy()
        def equal():return contiguous_geometry_equal(r,old,box,old_box,z,old_z)
        assert equal()
        for k in range(9):
            box.reshape(-1)[k]+=1e-12
            assert not equal()
            box[:]=old_box
            assert equal()
        if n:
            for k in sorted(set([0, min(255, r.size-1), r.size-1])):
                r.reshape(-1)[k]+=.125
                assert not equal()
                r[:]=old
                assert equal()
            if z is not None:
                z[-1]=0
                assert not equal()
                z[:]=old_z
                assert equal()
                # Change only the sign/high bit, not a low byte.
                info=np.iinfo(dtype)
                z[-1]=-1 if info.min < 0 else info.max ^ (1 << (info.bits-1))
                assert not equal()
                z[:]=old_z
                assert equal()
        box[0,1]=-0.0
        assert equal()
        box[0,0]=cp.nan;old_box[0,0]=cp.nan
        assert not equal()
        box[0,0]=cp.inf;old_box[0,0]=cp.inf
        assert equal()
        stream.synchronize()
