"""Frozen ae2ad15 filtered-pairs reference, for tests and benchmarks only.

This is deliberately independent of the production direct-candidate kernels.
Do not import this module from pydyn or expose a production reference switch.
"""
from contextlib import contextmanager
import cupy as cp
import numpy as np
from pydyn.neighbors.shared import NeighborView


_minimum_pairs = cp.ElementwiseKernel(
    'raw float64 r, raw float64 inv, raw int32 src, raw int32 dst, '
    'raw int64 images, int64 capacity',
    'raw int64 pairs, bool invalid',
    r'''
    pairs[2*i] = src[i]; pairs[2*i+1] = dst[i];
    double x = r[3*dst[i]] - r[3*src[i]];
    double y = r[3*dst[i]+1] - r[3*src[i]+1];
    double z = r[3*dst[i]+2] - r[3*src[i]+2];
    invalid = (i > 0 && src[i] == src[i-1] && dst[i] == dst[i-1])
           || (i >= capacity && src[i] == src[i-capacity]);
    for (int k=0; k<3; ++k) {
        double f = (x*inv[k] + y*inv[3+k]) + z*inv[6+k];
        invalid |= images[3*i+k] != -nearbyint(f);
    }
    ''', 'pydyn_checked_minimum_pairs', options=('--fmad=false',))


def filtered_minimum_pairs(self, state):
    """Borrow sorted int64 pairs after current-cell/image/capacity checks.

    Consumers may trust this exact built-in view, not arbitrary objects
    implementing a similarly named method. Exact snapshots still detect
    unannounced in-place geometry edits before reusing checked packets.
    """
    request = self._request
    if request.image_mode != 'minimum':
        raise ValueError('Declare a minimum-image request before execution')
    if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
        raise ValueError('Minimum-image pairs require FP64 geometry')
    self.find_neighbor(state)
    if request in self.service._pairs:
        return self.service._pairs[request]
    master = self.service._master
    box, pbc = master.validated_box, master.validated_pbc
    if not pbc.all():
        raise ValueError('Minimum-image pairs require full three-dimensional PBC')
    cell = self.service._pair_cells.get(request)
    if cell is None or not np.array_equal(cell[0], box):
        volume = np.linalg.det(box)
        areas = np.linalg.norm(np.cross(box[[1,2,0]], box[[2,0,1]]), axis=1)
        if np.any(volume / areas <= 2 * request.cutoff):
            raise ValueError('Cell heights must be > 2 * neighbor_rc')
        cell = (box.copy(), cp.asarray(np.linalg.inv(box)))
        self.service._pair_cells[request] = cell
    i, j, _, images = self.service._packets[(request.cutoff, request.list_type)]
    pairs = cp.empty((i.size, 2), dtype=cp.int64)
    if i.size:
        invalid = cp.empty(i.size, dtype=bool)
        _minimum_pairs(cp.ascontiguousarray(state.r), cell[1], i, j, images,
                       request.max_neighbors, pairs, invalid)
        if bool(invalid.any()):
            raise ValueError('Neighbor images, duplicates or capacity violate the minimum-image contract')
    self.service._pairs[request] = pairs
    return pairs


@contextmanager
def pair_path(path):
    """Temporary class patch preserves exact built-in provider type checks."""
    if path not in ("candidate", "filtered"):
        raise ValueError(path)
    original = NeighborView.find_minimum_pairs
    if path == "filtered":
        NeighborView.find_minimum_pairs = filtered_minimum_pairs
    try:
        yield
    finally:
        NeighborView.find_minimum_pairs = original
