"""Frozen 0e47641 static external-work gradient for controlled comparisons."""
from contextlib import contextmanager
from unittest.mock import patch
import cupy as cp


def separate_gradient(work, box):
    box = cp.asarray(box, dtype=float)
    return (work.hydrostatic_pressure * cp.linalg.det(box) * cp.eye(3)
            + box.T @ work.deviatoric_sigma @ box)

@contextmanager
def gradient_path(path):
    from pydyn.dynamics.ensembles import barostat_work, npt
    if path == 'separate':
        with patch.object(barostat_work, 'external_work_gradient_tensor', new=separate_gradient), \
             patch.object(npt, 'external_work_gradient_tensor', new=separate_gradient):
            yield
    elif path == 'fused':
        yield
    else:
        raise ValueError(path)
