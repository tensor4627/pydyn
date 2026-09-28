"""Frozen 9890bbf candidate-mask compaction for controlled comparisons."""
from contextlib import contextmanager
from unittest.mock import patch
import cupy as cp
import numpy as np
from pydyn.neighbors.shared import NeighborView

_pair_candidates = cp.ElementwiseKernel(
    'raw float64 r, raw float64 h, raw float64 inv, raw int32 src, raw int32 dst, '
    'raw int64 images, float64 cutoff2',
    'bool active, bool bad_image',
    r'''
    long long a = images[3*i], b = images[3*i+1], c = images[3*i+2];
    double sx = (a*h[0] + b*h[3]) + c*h[6];
    double sy = (a*h[1] + b*h[4]) + c*h[7];
    double sz = (a*h[2] + b*h[5]) + c*h[8];
    double x = r[3*dst[i]] - r[3*src[i]];
    double y = r[3*dst[i]+1] - r[3*src[i]+1];
    double z = r[3*dst[i]+2] - r[3*src[i]+2];
    double dx = x + sx, dy = y + sy, dz = z + sz;
    active = ((dx*dx + dy*dy) + dz*dz) < cutoff2;
    bad_image = false;
    if (active) {
        for (int k=0; k<3; ++k) {
            double f = (x*inv[k] + y*inv[3+k]) + z*inv[6+k];
            bad_image |= images[3*i+k] != -nearbyint(f);
        }
    }
    ''', 'frozen_pair_candidates', options=('--fmad=false',))


_pack_pairs = cp.ElementwiseKernel(
    'raw int64 selected, raw int32 src, raw int32 dst, raw bool bad_image, int64 capacity',
    'raw int64 pairs, bool invalid',
    r'''
    long long edge = selected[i];
    pairs[2*i] = src[edge]; pairs[2*i+1] = dst[edge];
    invalid = bad_image[edge]
           || (i > 0 && src[edge] == src[selected[i-1]] && dst[edge] == dst[selected[i-1]])
           || (i >= capacity && src[edge] == src[selected[i-capacity]]);
    ''', 'frozen_pack_minimum_pairs', options=('--fmad=false',))


def mask_minimum_pairs(self, state):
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
    self.service._prepare(state)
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
    # Borrow candidate topology directly. Ordinary filtered views stay lazy;
    # no Cartesian image-offset arrays or per-step edge sort are needed.
    i, j, images = master._idx_i, master._idx_j, master._images
    r, h = self.service._current_r, self.service._current_h
    active, bad_image = _pair_candidates(r, h, cell[1], i, j, images,
                                         request.cutoff**2, size=i.size)
    selected = cp.flatnonzero(active)
    pairs = cp.empty((selected.size, 2), dtype=cp.int64)
    if selected.size:
        invalid = cp.empty(selected.size, dtype=bool)
        _pack_pairs(selected, i, j, bad_image, request.max_neighbors, pairs, invalid)
        if bool(invalid.any()):
            raise ValueError('Neighbor images, duplicates or capacity violate the minimum-image contract')
    self.service._pairs[request] = pairs
    return pairs

@contextmanager
def compaction_path(path):
    if path == 'mask':
        with patch.object(NeighborView, 'find_minimum_pairs', new=mask_minimum_pairs):
            yield
    elif path == 'rows':
        yield
    else:
        raise ValueError(path)
