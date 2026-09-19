"""FP64 GPU cell bins and explicit images for row-vector cells.

Reciprocal cell heights bound the fractional stencil, including skew/small
cells. Count/fill CSR storage has no fixed per-atom neighbor limit.
"""
import math

import cupy as cp
import numpy as np
from . import _cell_prepare


_SEARCH = cp.RawKernel(r'''
extern "C" __global__ void search(
    const int N, const double* r, const double* h,
    const long long* atom_images, const int* atom_bins,
    const int* bins, const int* reach, const int* periodic,
    const long long* starts, const int* contents,
    const double cutoff2, const int fill, long long* counts,
    const long long* rows, int* src, int* dst, long long* images)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;
    long long count = 0;
    for (int z = -reach[2]; z <= reach[2]; ++z)
    for (int y = -reach[1]; y <= reach[1]; ++y)
    for (int x = -reach[0]; x <= reach[0]; ++x) {
        int b[3], image[3];
        int delta[3] = {x, y, z};
        bool valid = true;
        for (int k = 0; k < 3; ++k) {
            int q = atom_bins[3*i+k] + delta[k];
            image[k] = 0;
            if (periodic[k]) {
                image[k] = q >= 0 ? q / bins[k] : -1 - (-1-q) / bins[k];
                b[k] = q - image[k] * bins[k];
            } else {
                b[k] = q;
                if (q < 0 || q >= bins[k]) valid = false;
            }
        }
        if (!valid) continue;
        long long bin = b[0] + (long long)bins[0] * (b[1] + (long long)bins[1]*b[2]);
        for (long long a = starts[bin]; a < starts[bin+1]; ++a) {
            int j = contents[a];
            if (i == j && image[0] == 0 && image[1] == 0 && image[2] == 0) continue;
            double v[3];
            for (int k = 0; k < 3; ++k)
                v[k] = (r[3*j+k] - r[3*i+k]) +
                    ((image[0]*h[k] + image[1]*h[3+k]) + image[2]*h[6+k]);
            if ((v[0]*v[0] + v[1]*v[1]) + v[2]*v[2] < cutoff2) {
                if (fill) {
                    long long e = rows[i] + count;
                    src[e] = i; dst[e] = j;
                    for (int k = 0; k < 3; ++k)
                        images[3*e+k] = (long long)image[k] +
                            atom_images[3*i+k] - atom_images[3*j+k];
                }
                ++count;
            }
        }
    }
    if (!fill) counts[i] = count;
}
''', "search", options=("--fmad=false",))


def build_candidates(positions, box, box_host, pbc, radius):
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
    _SEARCH(*launch, (*args, np.int32(0), counts, empty_l, empty_i, empty_i, empty_l))
    rows = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.cumsum(counts)))
    total, maximum = cp.asnumpy(cp.stack((rows[-1], counts.max()))).tolist()
    i = cp.empty(total, dtype=cp.int32)
    j = cp.empty_like(i)
    images = cp.empty((total, 3), dtype=cp.int64)
    if total:
        _SEARCH(*launch, (*args, np.int32(1), counts, rows, i, j, images))
    return i, j, images, maximum, atom_images


def smallest_stretch(reference_box, box):
    """Lower bound on the length of any affinely deformed reference vector."""
    deformation = np.linalg.solve(reference_box, box)
    return float(np.linalg.svd(deformation, compute_uv=False)[-1]), deformation
