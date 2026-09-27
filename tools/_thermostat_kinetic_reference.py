"""Original atomic kinetic preparation for tests and paired benchmarks."""
from contextlib import contextmanager
from unittest.mock import patch


def _disabled(*args, **kwargs):
    return None


@contextmanager
def kinetic_path(path):
    from pydyn.dynamics.ensembles import _chain_kernels
    if path == 'separate':
        with patch.object(_chain_kernels, 'atomic_chain_step', new=_disabled):
            yield
    elif path == 'fused':
        yield
    else:
        raise ValueError(path)
