"""Frozen boolean-mask geometry reductions, for paired validation only."""
from contextlib import contextmanager
from unittest.mock import patch
import cupy as cp

_force = cp.ElementwiseKernel(
    'raw float64 r, raw float64 old_r, raw Z z, raw Z old_z, '
    'raw float64 box, raw float64 old_box', 'bool same', r'''
    same = z[i] == old_z[i];
    for (int k=0; k<3; ++k) same &= r[3*i+k] == old_r[3*i+k];
    if (i==0) for (int k=0; k<9; ++k) same &= box[k] == old_box[k];
    ''', 'pydyn_reference_geometry_equal')
_sampling = cp.ElementwiseKernel(
    'raw float64 r, raw float64 old_r, raw float64 box, raw float64 old_box, int64 n',
    'bool same', r'''
    same = true;
    if (i < n) same = r[i] == old_r[i];
    if (i < 9) same &= box[i] == old_box[i];
    ''', 'pydyn_reference_sampling_equal')


def mask_equal(r, old_r, box, old_box, z=None, old_z=None):
    if z is None:
        return bool(_sampling(r, old_r, box, old_box, r.size, size=max(r.size, 9)).all())
    return bool(_force(r, old_r, z, old_z, box, old_box, size=z.size).all())


@contextmanager
def reduction_path(path):
    from pydyn.forces import _geometry_cache
    from pydyn.sampling.integrations import _geometry
    if path == 'mask':
        with patch.object(_geometry_cache, 'contiguous_geometry_equal', new=mask_equal), \
             patch.object(_geometry, 'contiguous_geometry_equal', new=mask_equal):
            yield
    elif path == 'status':
        yield
    else:
        raise ValueError(path)
