"""Retain matrix preparation as the reference for direct NPT flow coefficients."""
from contextlib import contextmanager
from unittest.mock import patch


def _matrix_only(*args, **kwargs):
    # A normal function must not retain arguments: a Mock would keep all old
    # coordinate/momentum arrays alive and distort allocation timing.
    return None


@contextmanager
def coefficient_path(path):
    from pydyn.dynamics.ensembles import _linear_kernels
    if path == 'matrix':
        with patch.object(_linear_kernels, 'direct_evolve', new=_matrix_only):
            yield
    elif path == 'direct':
        yield
    else:
        raise ValueError('unknown coefficient path')
