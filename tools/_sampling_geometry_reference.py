"""Frozen 512adb8 lifecycle comparison, for tests and benchmarks only."""
from contextlib import contextmanager


def separate_geometry_guard(self, state):
    import cupy as cp
    if (self._geometry is None
            or not bool(cp.array_equal(state.r, self._geometry[0]))
            or not bool(cp.array_equal(state.box, self._geometry[1]))):
        raise ValueError('Geometry changed without a supported integration notification')


@contextmanager
def geometry_path(name):
    from pydyn.sampling import PyGASForceModel
    original = PyGASForceModel._assert_geometry
    if name not in ('fused', 'separate'):
        raise ValueError(name)
    try:
        if name == 'separate':
            PyGASForceModel._assert_geometry = separate_geometry_guard
        yield
    finally:
        PyGASForceModel._assert_geometry = original
