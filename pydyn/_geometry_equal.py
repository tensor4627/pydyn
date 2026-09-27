"""Private exact comparison for already checked contiguous device geometry."""
import numpy as np
import cupy as cp

_compare = cp.RawKernel(r'''extern "C" __global__ void geometry_status(
 const double* r, const double* old_r, const double* box, const double* old_box,
 const unsigned char* z, const unsigned char* old_z, long long nr,
 long long nz, unsigned int* status) {
 long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
 bool different = false;
 if (i < nr) different |= r[i] != old_r[i];
 if (i < 9) different |= box[i] != old_box[i];
 // Equal integer dtypes use exact byte equality, including unsigned high bits.
 if (i < nz) different |= z[i] != old_z[i];
 int bad = __syncthreads_or(different);
 if (threadIdx.x == 0 && bad) atomicOr(status, 1u);
}''', 'geometry_status')


def contiguous_geometry_equal(r, old_r, box, old_box, z=None, old_z=None):
    """Return exact equality on the current stream; callers validate all storage.

    Floating values use numeric equality (NaN misses, signed zeros match).
    Species, when present, must have identical integer dtype and shape.
    Each call owns its status, so no flag is reused across streams or states.
    """
    nz = 0 if z is None else z.nbytes
    status = cp.empty((), dtype=cp.uint32)
    cp.cuda.runtime.memsetAsync(status.data.ptr, 0, 4, cp.cuda.get_current_stream().ptr)
    count = max(r.size, nz, 9)
    _compare(((count + 255) // 256,), (256,),
             (r, old_r, box, old_box, r if z is None else z,
              old_r if z is None else old_z, np.int64(r.size), np.int64(nz), status))
    return not bool(status)
