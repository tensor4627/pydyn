"""Original component-by-component cell momentum update for paired validation."""
from contextlib import contextmanager
from unittest.mock import patch


def _disabled(*args, **kwargs):
    return False


@contextmanager
def drive_path(path):
    from pydyn.dynamics.ensembles import _drive_kernels
    if path == 'components':
        with patch.object(_drive_kernels, 'update', new=_disabled):
            yield
    elif path == 'fused':
        yield
    else:
        raise ValueError(path)
