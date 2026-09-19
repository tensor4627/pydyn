"""Exact lifecycle guard for the CuPy sampling bridge."""
import cupy as cp

_equal = cp.ElementwiseKernel(
    'raw float64 r, raw float64 old_r, raw float64 box, raw float64 old_box, int64 n',
    'bool same', r'''
    same = true;
    if (i < n) same = r[i] == old_r[i];
    if (i < 9) same &= box[i] == old_box[i];
    ''', 'pydyn_sampling_geometry_equal')


def geometry_matches(state, snapshot):
    """Compare owned snapshots exactly, with one host read for normal FP64 storage.

    Keep array_equal semantics for unsupported layouts/dtypes. Never use object
    identity or step counters to accept coordinates modified in place.
    """
    if snapshot is None:
        return False
    arrays = (state.r, snapshot[0], state.box, snapshot[1])
    device = cp.cuda.runtime.getDevice()
    if (all(type(a) is cp.ndarray and a.dtype == cp.float64
            and a.flags.c_contiguous and a.device.id == device for a in arrays)
            and state.r.shape == snapshot[0].shape
            and state.r.ndim == 2 and state.r.shape[1] == 3
            and state.box.shape == snapshot[1].shape == (3, 3)):
        return bool(_equal(*arrays, state.r.size, size=max(state.r.size, 9)).all())
    return (bool(cp.array_equal(state.r, snapshot[0]))
            and bool(cp.array_equal(state.box, snapshot[1])))
