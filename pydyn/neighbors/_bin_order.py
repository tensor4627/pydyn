"""Stable atom order within trusted, producer-owned cell bins.

Atomic scatter is only an intermediate permutation. Sorting each bin by atom
index restores the stable global argsort order before neighbor search begins.
"""
import cupy as cp
import numpy as np

scatter = cp.RawKernel(r"""
extern "C" __global__ void scatter_bins(
    const long long* ids, const long long* starts,
    int* cursor, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int bin = ids[i];
        int slot = atomicAdd(cursor + bin, 1);
        out[starts[bin] + slot] = i;
    }
}
""", 'scatter_bins')

sort = cp.RawKernel(r"""
extern "C" __global__ void sort_bins(const long long* starts, int* out) {
    extern __shared__ int values[];
    int t = threadIdx.x;
    long long start = starts[blockIdx.x];
    long long count = starts[blockIdx.x+1] - start;
    values[t] = t < count ? out[start+t] : 2147483647;
    __syncthreads();
    for (int k = 2; k <= blockDim.x; k <<= 1) {
        for (int d = k >> 1; d; d >>= 1) {
            int other = t ^ d;
            // One writer per pair; finish every exchange before the next stage.
            if (other > t) {
                int a = values[t], b = values[other];
                if ((t & k) ? a < b : a > b) {
                    values[t] = b;
                    values[other] = a;
                }
            }
            __syncthreads();
        }
    }
    if (t < count) out[start+t] = values[t];
}
""", 'sort_bins')


def ordered_contents(ids, counts, starts):
    """Return owned int32 indices; dense bins retain global stable argsort.

    IDs/counts/starts are generated together by the internal cell-bin producer.
    This helper does not accept unchecked external CSR or arbitrary bin IDs.
    """
    n = ids.size
    if not n:
        return cp.empty(0, dtype=cp.int32)
    if n > 2**30 or counts.size > 2**31 - 1:
        return cp.argsort(ids).astype(cp.int32)
    maximum = int(counts.max())
    width = 1 << (max(1, maximum) - 1).bit_length()
    if width > 1024:
        return cp.argsort(ids).astype(cp.int32)
    cursor = cp.zeros(counts.size, dtype=cp.int32)
    result = cp.empty(n, dtype=cp.int32)
    scatter(((n+127)//128,), (128,), (ids, starts, cursor, result, np.int32(n)))
    sort((counts.size,), (width,), (starts, result), shared_mem=width*4)
    return result
