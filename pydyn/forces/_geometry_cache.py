"""Fused exact geometry equality; unsupported storage retains generic matching."""
import cupy as cp

_equal = cp.ElementwiseKernel(
    'raw float64 r, raw float64 old_r, raw Z z, raw Z old_z, '
    'raw float64 box, raw float64 old_box', 'bool same', r'''
    same = z[i] == old_z[i];
    for (int k=0; k<3; ++k) same &= r[3*i+k] == old_r[3*i+k];
    if (i==0) for (int k=0; k<9; ++k) same &= box[k] == old_box[k];
    ''', 'pydyn_exact_geometry_equal')


def geometry_equal(old, state):
    """Return bool, or None to request the general exact comparator."""
    if state.N < 1 or set(old) != {'N', 'r', 'box', 'atomic_number', 'pbc'}:
        return None
    if type(old['N']) is not type(state.N) or old['N'] != state.N:
        return False
    if any(getattr(state, 'has_extension', lambda name: False)(name)
           for name in ('r', 'box', 'atomic_number', 'pbc')):
        return None
    device = cp.cuda.runtime.getDevice()
    for name, shape in [('r', (state.N, 3)), ('box', (3, 3)), ('atomic_number', (state.N,))]:
        left, right = old[name], getattr(state, name)
        if type(left) is not cp.ndarray or type(right) is not cp.ndarray:
            return None
        if left.dtype != right.dtype or left.shape != right.shape or left.device.id != right.device.id:
            return False
        if (left.shape != shape or left.device.id != device
                or not left.flags.c_contiguous or not right.flags.c_contiguous):
            return None
        if (name != 'atomic_number' and left.dtype != cp.float64
                or name == 'atomic_number' and left.dtype.kind not in 'iu'):
            return None
    return bool(_equal(state.r, old['r'], state.atomic_number, old['atomic_number'],
                       state.box, old['box'], size=state.N).all())
