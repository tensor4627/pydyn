"""Stable row-local minimum-image selection from owned candidate CSR."""
import cupy as cp
import numpy as np

_SELECT = cp.RawKernel(r'''
extern "C" __global__ void select_rows(
    int n, long long edges, const long long* rows,
    const int* src, const int* dst, const long long* images,
    const double* r, const double* h, const double* inv, double cutoff2,
    long long capacity, unsigned int* selected, long long* counts, unsigned long long* flags) {
    long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int center = thread / 32, lane = thread & 31;
    if (center >= n) return;
    if (!center && !lane) counts[0] = 0;
    long long start = rows[center], end = rows[center+1];
    if (start < 0 || end < start || end > edges) {
        if (!lane) { counts[center+1] = 0; atomicExch(flags+n+1,1ULL); }
        return;
    }
    long long count = 0;
    int previous = -1;
    bool invalid = rows[0] != 0 || rows[n] != edges;
    for (long long base = start; base < end; base += 32) {
        long long edge = base + lane;
        int j = 0;
        bool active = false, bad = false;
        if (edge < end) {
            j = dst[edge];
            bad = src[edge] != center || j < 0 || j >= n;
            if (!bad) {
                long long a=images[3*edge], b=images[3*edge+1], c=images[3*edge+2];
                double sx=(a*h[0]+b*h[3])+c*h[6];
                double sy=(a*h[1]+b*h[4])+c*h[7];
                double sz=(a*h[2]+b*h[5])+c*h[8];
                double x=r[3*j]-r[3*center];
                double y=r[3*j+1]-r[3*center+1];
                double z=r[3*j+2]-r[3*center+2];
                double dx=x+sx, dy=y+sy, dz=z+sz;
                active=((dx*dx+dy*dy)+dz*dz) < cutoff2;
                if (active) {
                    for (int k=0;k<3;++k) {
                        double f=(x*inv[k]+y*inv[3+k])+z*inv[6+k];
                        bad |= images[3*edge+k] != -nearbyint(f);
                    }
                }
            }
        }
        unsigned mask=__ballot_sync(0xffffffffu, active);
        unsigned lower=mask & ((1u<<lane)-1);
        int previous_lane=lower ? 31-__clz(lower) : 0;
        int preceding=__shfl_sync(0xffffffffu,j,previous_lane);
        bad |= active && j == (lower ? preceding : previous);
        invalid |= __ballot_sync(0xffffffffu,bad) != 0;
        if (!lane) selected[(start>>5)+center+((base-start)>>5)] = mask;
        int last=mask ? 31-__clz(mask) : 0;
        int last_j=__shfl_sync(0xffffffffu,j,last);
        if (mask) previous=last_j;
        count += __popc(mask);
    }
    if (!lane) {
        counts[center+1]=count;
        if (invalid || count>capacity) atomicExch(flags+n+1,1ULL);
    }
}
''', 'select_rows', options=('--fmad=false',))

_PACK = cp.RawKernel(r'''
extern "C" __global__ void pack_rows(
    int n, const long long* candidates, const long long* output_rows,
    const int* dst, const unsigned int* selected, long long* pairs) {
    long long thread=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    int center=thread/32, lane=thread&31;
    if (center>=n) return;
    long long start=candidates[center], end=candidates[center+1];
    long long output=output_rows[center];
    for (long long base=start; base<end; base+=32) {
        unsigned mask=selected[(start>>5)+center+((base-start)>>5)];
        if (mask & (1u<<lane)) {
            long long slot=output+__popc(mask & ((1u<<lane)-1));
            pairs[2*slot]=center;
            pairs[2*slot+1]=dst[base+lane];
        }
        output+=__popc(mask);
    }
}
''', 'pack_rows')


_PAD = cp.RawKernel(r'''extern "C" __global__ void pad_pairs(long long* pairs,
 bool* mask,const long long* count,long long capacity,long long n) {
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=capacity)return;
 bool active=i<count[0];mask[i]=active;
 // Distributed self-pairs avoid concentrating zero-gradient padding at atom 0.
 if(!active){pairs[2*i]=i%n;pairs[2*i+1]=i%n;}
}''','pad_pairs')


def minimum_pairs(r, h, inv, src, dst, images, rows, cutoff2, capacity, *, masked=False):
    """Return owned pairs or None for unsupported storage/missing CSR rows.

    Caller validates current geometry and owns canonical candidate CSR. Only
    row counts are scanned; scratch holds one selection bit per candidate plus row alignment padding.
    """
    n, edges = len(r), src.size
    if not 0 < n <= 2**29 or not 0 < capacity <= np.iinfo(np.int64).max:
        return None
    device = cp.cuda.runtime.getDevice()
    specs = ((r,(n,3),cp.float64),(h,(3,3),cp.float64),(inv,(3,3),cp.float64),
             (src,(edges,),cp.int32),(dst,(edges,),cp.int32),
             (images,(edges,3),cp.int64),(rows,(n+1,),cp.int64))
    if any(type(a) is not cp.ndarray or a.shape != shape or a.dtype != dtype
           or not a.flags.c_contiguous or a.device.id != device for a,shape,dtype in specs):
        return None
    selected = cp.empty((edges+31)//32+n, dtype=cp.uint32)
    buffer = cp.zeros(n+2, dtype=cp.int64)
    output_rows = buffer[:-1]
    launch = (((n*32+127)//128,), (128,))
    _SELECT(*launch, (np.int32(n),np.int64(edges),rows,src,dst,images,r,h,inv,
                     np.float64(cutoff2),np.int64(capacity),selected,output_rows,buffer))
    cp.cumsum(output_rows, out=output_rows)
    if masked:
        if int(buffer[-1]):
            raise ValueError('Neighbor images, duplicates or capacity violate the minimum-image contract')
        pairs = cp.empty((n*capacity, 2), dtype=cp.int64)
        _PACK(*launch, (np.int32(n),rows,output_rows,dst,selected,pairs))
        count = output_rows[-1].copy()
        mask = cp.empty(n*capacity,dtype=cp.bool_)
        _PAD(((n*capacity+255)//256,),(256,),(pairs,mask,count,np.int64(n*capacity),np.int64(n)))
        return pairs, mask, count
    total, invalid = buffer[-2:].get().tolist()
    if invalid:
        raise ValueError('Neighbor images, duplicates or capacity violate the minimum-image contract')
    pairs = cp.empty((total,2),dtype=cp.int64)
    if total:
        _PACK(*launch, (np.int32(n),rows,output_rows,dst,selected,pairs))
    return pairs
