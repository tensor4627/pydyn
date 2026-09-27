"""Canonicalize freshly built, center-grouped candidate graphs on the GPU."""
import cupy as cp


_ROW_SORT = cp.RawKernel(r'''
struct Edge {
    long long x, y, z;
    int j;
};
__device__ bool less_edge(const Edge& a, const Edge& b) {
    if (a.j != b.j) return a.j < b.j;
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    return a.z < b.z;
}
extern "C" __global__ void sort_rows(
    const long long* rows, int* neighbors, long long* images)
{
    extern __shared__ Edge edges[];
    int t = threadIdx.x;
    long long start = rows[blockIdx.x];
    long long count = rows[blockIdx.x+1] - start;
    Edge value;
    value.j = 2147483647; value.x = value.y = value.z = 0;
    if (t < count) {
        value.j = neighbors[start+t];
        value.x = images[3*(start+t)];
        value.y = images[3*(start+t)+1];
        value.z = images[3*(start+t)+2];
    }
    edges[t] = value;
    __syncthreads();
    for (int k = 2; k <= blockDim.x; k <<= 1) {
        for (int d = k >> 1; d; d >>= 1) {
            int other = t ^ d;
            // Each pair has one writer. All accesses finish before next stage.
            if (other > t) {
                Edge a = edges[t], b = edges[other];
                bool ascending = (t & k) == 0;
                if (ascending ? less_edge(b, a) : less_edge(a, b)) {
                    edges[t] = b; edges[other] = a;
                }
            }
            __syncthreads();
        }
    }
    if (t < count) {
        value = edges[t];
        neighbors[start+t] = value.j;
        images[3*(start+t)] = value.x;
        images[3*(start+t)+1] = value.y;
        images[3*(start+t)+2] = value.z;
    }
}
''', 'sort_rows')


def sort_candidate_rows(i, j, images, n, maximum):
    """Sort owned search outputs by (i,j,Sx,Sy,Sz), retaining every image.

    The count/fill search emits contiguous center rows. Only this private
    producer contract permits sorting in place; never pass borrowed views.
    Dense/multiple-image rows beyond the block limit retain global lexsort.
    Equal keys are identical in all returned fields, so no tie is discarded.
    """
    if maximum > 1024:
        order = cp.lexsort(cp.stack((images[:, 2], images[:, 1], images[:, 0], j, i)))
        return i[order], j[order], images[order], None
    rows = cp.searchsorted(i, cp.arange(n + 1, dtype=cp.int32)).astype(cp.int64)
    if i.size:
        width = 1 << (max(1, int(maximum)) - 1).bit_length()
        # Edge has three int64 fields, one int32 field and 4-byte tail padding.
        _ROW_SORT((int(n),), (width,), (rows, j, images), shared_mem=32 * width)
    return i, j, images, rows
