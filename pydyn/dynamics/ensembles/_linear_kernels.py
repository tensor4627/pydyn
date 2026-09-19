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
    from .barostat import BarostatConfig
    return (type(config) is BarostatConfig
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
