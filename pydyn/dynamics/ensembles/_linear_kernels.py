"""Exact componentwise affine flow for a structurally diagonal NPT rate."""
import cupy as cp


_homogeneous = cp.ElementwiseKernel(
    'float64 x, float64 rate, float64 dt', 'float64 y',
    'y = x * exp(rate * dt);', 'pydyn_diagonal_flow',
    options=('--fmad=false',))
_affine = cp.ElementwiseKernel(
    'float64 x, float64 rate, float64 dt, float64 b', 'float64 y',
    '''double z = rate * dt;
       double rel = fabs(z) < 1e-12 ? 1.0 + z / 2.0 + z*z / 6.0 : expm1(z) / z;
       y = x * exp(z) + (dt * b) * rel;''',
    'pydyn_diagonal_affine_flow', options=('--fmad=false',))


def compatible(config, A, X, b):
    # Only the built-in configuration guarantees that these components cannot
    # generate off-diagonal rates. Never infer diagonality from a tolerance.
    from .barostat import BarostatConfig, _COMPILER_METHODS
    return (type(config) is BarostatConfig
            and getattr(config.rate_tensor, '__func__', config.rate_tensor)
                is _COMPILER_METHODS['rate_tensor']
            and all(c in ('x', 'y', 'z') for c in config.components)
            and all(isinstance(a, cp.ndarray) and a.dtype == cp.float64
                    and a.device.id == cp.cuda.runtime.getDevice()
                    for a in (A, X) + (() if b is None else (b,)))
            and A.shape == (3, 3) and X.ndim == 2 and X.shape[1] == 3
            and (b is None or b.shape == X.shape))


def evolve(A, X, dt, b=None):
    # ElementwiseKernel supports strided inputs and honors the current stream.
    rates = A.diagonal()[None, :]
    if b is None:
        return _homogeneous(X, rates, dt)
    return _affine(X, rates, dt, b)


_coefficients = cp.RawKernel(r'''
extern "C" __global__ void coefficients(const double* p, const double* w,
    int ax, int ay, int az, int count, long long n, int mode, double dt,
    double* out) {
    int axis = threadIdx.x;
    if (axis >= 3) return;
    int index = axis == 0 ? ax : (axis == 1 ? ay : az);
    double rate = index < 0 ? 0.0 : p[index] / w[index];
    if (mode == 2) {
        double correction = 0.0;
        for (int k=0; k<count; ++k) correction += p[k] / w[k];
        correction /= (double)(count * n);
        rate = -(rate + correction);
    }
    double z = rate * dt;
    out[axis] = exp(z);
    out[3+axis] = fabs(z) < 1e-12 ? 1.0 + z/2.0 + z*z/6.0 : expm1(z)/z;
}
''', 'coefficients', options=('--fmad=false',))

_apply_coefficients = cp.ElementwiseKernel(
    'float64 x, float64 source, raw float64 mass, raw float64 coefficients, '
    'float64 dt, float64 force_scale, int32 mode', 'float64 y', r'''
    int axis = i % 3;
    y = x * coefficients[axis];
    if (mode != 0) {
        double b = mode == 1 ? source / mass[i/3] : force_scale * source;
        y += (dt * b) * coefficients[3+axis];
    }
    ''', 'pydyn_apply_flow_coefficients', options=('--fmad=false',))


def direct_evolve(config, barostat, X, dt, box, *, n, mode, source=None, masses=None,
                  force_scale=1.):
    """Prepare axis coefficients once, then update owned output in one pass.

    None requests the retained matrix/spectral implementation. Only fresh
    coefficients are reused within this call; no state-dependent values persist.
    """
    import numpy as np
    if not compatible(config, box, X, source):
        return None
    if (n < 1 or not config.components or 'rate_tensor' in vars(config)
            or config.components != tuple(c for c in ('x', 'y', 'z') if c in config.components)):
        return None
    arrays = (barostat.box_p, barostat.W, X) + (() if source is None else (source,))
    if masses is not None:
        arrays += (masses,)
    if not all(type(a) is cp.ndarray and a.dtype == cp.float64
               and a.flags.c_contiguous and a.device.id == X.device.id for a in arrays):
        return None
    count = len(config.components)
    if barostat.box_p.shape != (count,) or barostat.W.shape != (count,):
        return None
    if mode != 'box' and X.shape != (n, 3):
        return None
    if mode == 'position' and (masses is None or masses.shape != (n,)):
        return None
    if mode != 'box' and source is None:
        return None
    code = {'box': 0, 'position': 1, 'momentum': 2}[mode]
    axes = [config.components.index(axis) if axis in config.components else -1
            for axis in ('x', 'y', 'z')]
    coefficients = cp.empty(6, dtype=cp.float64)
    _coefficients((1,), (32,), (barostat.box_p, barostat.W,
        *(np.int32(axis) for axis in axes), np.int32(count), np.int64(n),
        np.int32(code), np.float64(dt), coefficients))
    return _apply_coefficients(X, X if source is None else source,
        barostat.W if masses is None else masses, coefficients, dt, force_scale, code)
