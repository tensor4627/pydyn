"""Frozen 31de313 stable global bin ordering for tests and benchmarks."""
import math
from contextlib import contextmanager
from unittest.mock import patch
import cupy as cp
import numpy as np
from pydyn.neighbors import _cell_prepare
from pydyn.neighbors._cell_list import (
    _capture_supported, _SEARCH, _CAPTURE, _OVERFLOW, _PACK_CAPTURE,
)

def global_build_candidates(positions, box, box_host, pbc, radius):
    """Return full directed image graph, max row length and atom windings."""
    n = len(positions)
    inverse = np.linalg.inv(box_host)
    heights = 1.0 / np.linalg.norm(inverse, axis=0)
    fractional = positions @ cp.asarray(inverse)
    atom_images = _cell_prepare.windings(fractional, pbc)
    if atom_images is None:
        if not bool(cp.isfinite(fractional).all() & (cp.abs(fractional) < 2**40).all()):
            raise ValueError("Fractional coordinates must be finite and have magnitude < 2**40")
        atom_images = cp.where(cp.asarray(pbc), cp.floor(fractional), 0).astype(cp.int64)
    wrapped = cp.ascontiguousarray(positions - atom_images @ box)
    fractional -= atom_images
    if np.all(pbc):
        # Periodic bounds are constants; the extrema cannot affect these values.
        origin, span = np.zeros(3), np.ones(3)
    else:
        lo = cp.asnumpy(cp.min(fractional, axis=0))
        hi = cp.asnumpy(cp.max(fractional, axis=0))
        origin = np.where(pbc, 0., lo)
        span = np.where(pbc, 1., np.maximum(hi - lo, radius / heights))
    widths = span * heights
    proposed = np.floor(widths / radius)
    # Coarsen bins to bound memory in vacuum/sparse systems.
    budget = max(1024, 8 * n)
    bins = np.maximum(1, np.minimum(proposed, budget)).astype(np.int64)
    while math.prod(int(b) for b in bins) > budget:
        k = int(np.argmax(bins))
        bins[k] = max(1, int(bins[k]) // 2)
    extent = radius * bins / widths
    if not np.isfinite(extent).all() or np.any(extent >= np.iinfo(np.int32).max // 4):
        raise ValueError("Periodic image stencil exceeds supported integer range")
    reach = np.maximum(1, np.ceil(extent)).astype(np.int64)
    reach = np.where(pbc, reach, np.minimum(reach, bins - 1))
    if math.prod(2 * int(r) + 1 for r in reach) > 1_000_000:
        raise ValueError("Periodic cell requires too many image bins; reduce cutoff or cell skew")
    packed = _cell_prepare.bin_atoms(fractional, origin, bins / span, bins)
    if packed is None:
        atom_bins = cp.floor((fractional - cp.asarray(origin)) * cp.asarray(bins / span))
        atom_bins = cp.ascontiguousarray(cp.clip(atom_bins, 0, cp.asarray(bins - 1)), dtype=cp.int32)
        ids = atom_bins[:, 0].astype(cp.int64) + bins[0] * (
            atom_bins[:, 1].astype(cp.int64) + bins[1] * atom_bins[:, 2])
        bin_counts = cp.bincount(ids, minlength=math.prod(int(b) for b in bins))
    else:
        atom_bins, ids, bin_counts = packed
    contents = cp.argsort(ids).astype(cp.int32)
    starts = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.cumsum(bin_counts, dtype=cp.int64)))
    counts = cp.empty(n, dtype=cp.int64)
    empty_i = cp.empty(0, dtype=cp.int32)
    empty_l = cp.empty(0, dtype=cp.int64)
    args = (np.int32(n), wrapped, box, atom_images, atom_bins,
            cp.asarray(bins, dtype=cp.int32), cp.asarray(reach, dtype=cp.int32),
            cp.asarray(pbc, dtype=cp.int32), starts, contents, np.float64(radius * radius))
    launch = ((n + 127) // 128,), (128,)
    capture = cp.empty(n * 64 * 4, dtype=cp.int32) if _capture_supported(n) else None
    count_args = (*args, np.int32(0), counts, empty_l, empty_i, empty_i, empty_l)
    if capture is None:
        _SEARCH(*launch, count_args)
    else:
        _CAPTURE(*launch, (*count_args, capture))
    rows = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.cumsum(counts)))
    total, maximum = cp.asnumpy(cp.stack((rows[-1], counts.max()))).tolist()
    i = cp.empty(total, dtype=cp.int32)
    j = cp.empty_like(i)
    images = cp.empty((total, 3), dtype=cp.int64)
    if total:
        fill_args = (*args, np.int32(1), counts, rows, i, j, images)
        if capture is None:
            _SEARCH(*launch, fill_args)
        else:
            _PACK_CAPTURE(*launch, (np.int32(n), capture, counts, rows, atom_images, i, j, images))
            # Only overflowing rows repeat the distance search; no edge is dropped.
            if maximum > 64:
                _OVERFLOW(*launch, fill_args)
    return i, j, images, maximum, atom_images


@contextmanager
def bin_order_path(path):
    if path == 'global':
        from pydyn.neighbors import _cell_list, verlet_cuda_neighbor
        with patch.object(_cell_list, 'build_candidates', new=global_build_candidates), \
             patch.object(verlet_cuda_neighbor, 'build_candidates', new=global_build_candidates):
            yield
    elif path == 'local':
        yield
    else:
        raise ValueError(path)
