"""The legacy CUDA neighbor backend uses stream 0 behind the CuPy wrapper."""

import cupy as cp
import numpy as np
from ase.build import bulk

from pydyn import State
from pydyn.neighbors.cuda_neighbor import CudaNeighborList


def _canonical(edges):
    rows = np.column_stack([cp.asnumpy(part) for part in edges])
    return rows[np.lexsort(rows.T[::-1])]


def test_legacy_neighbor_search_on_nondefault_stream():
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    reference = State().from_atoms(atoms)
    expected = _canonical(CudaNeighborList(reference.N, 64, 3.).find_neighbor(reference))
    assert len(expected) == 384

    state = State().from_atoms(atoms)
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        state.r = state.r.copy()
        actual = CudaNeighborList(state.N, 64, 3.).find_neighbor(state)
        # Consume immediately on the caller's stream, before any host sync.
        copied = tuple(part.copy() for part in actual)
    stream.synchronize()
    np.testing.assert_array_equal(_canonical(copied), expected)
