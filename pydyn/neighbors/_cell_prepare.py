"""Exact FP64 winding and bin preparation; matrix products stay with the caller."""
import math
import numpy as np
import cupy as cp

_wind = cp.RawKernel(r'''extern "C" __global__ void prepare_wind(
 const double* f, long long size, int periodic, long long* images, unsigned int* status) {
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 bool valid=true;
 if(i<size) {
   double value=f[i];
   valid=isfinite(value) && fabs(value)<1099511627776.0;
   images[i]=valid && (periodic & (1<<(i%3))) ? (long long)floor(value) : 0;
 }
 int bad=__syncthreads_or(!valid);
 if(threadIdx.x==0 && bad) atomicOr(status,1u);
}''', 'prepare_wind', options=('--fmad=false',))

_bins = cp.RawKernel(r'''extern "C" __global__ void prepare_bins(
 const double* f, long long n, double ox, double oy, double oz,
 double sx, double sy, double sz, long long bx, long long by, long long bz,
 int* bins, long long* ids, unsigned long long* counts) {
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n) return;
 const double origin[3]={ox,oy,oz}, scale[3]={sx,sy,sz};
 const long long shape[3]={bx,by,bz}; int b[3];
 for(int k=0;k<3;++k) {
   double value=floor((f[3*i+k]-origin[k])*scale[k]);
   b[k]=(int)fmin(fmax(value,0.0),(double)(shape[k]-1));
   bins[3*i+k]=b[k];
 }
 long long id=(long long)b[0]+bx*((long long)b[1]+by*(long long)b[2]);
 ids[i]=id;
 atomicAdd(counts+id,1ull);
}''', 'prepare_bins', options=('--fmad=false',))


def _supported(fractional):
    return (type(fractional) is cp.ndarray and fractional.dtype==cp.float64
            and fractional.ndim==2 and fractional.shape[1]==3 and len(fractional)>0
            and fractional.flags.c_contiguous
            and fractional.device.id==cp.cuda.runtime.getDevice())


def windings(fractional,pbc):
    """Return owned integer windings, or None for the legacy storage path."""
    if (not _supported(fractional) or type(pbc) is not np.ndarray
            or pbc.dtype!=np.bool_ or pbc.shape!=(3,)):
        return None
    images=cp.empty(fractional.shape,dtype=cp.int64)
    status=cp.empty((),dtype=cp.uint32)
    cp.cuda.runtime.memsetAsync(status.data.ptr,0,4,cp.cuda.get_current_stream().ptr)
    periodic=sum(1<<k for k in range(3) if pbc[k])
    _wind(((fractional.size+255)//256,),(256,),
          (fractional,np.int64(fractional.size),np.int32(periodic),images,status))
    if bool(status):
        raise ValueError('Fractional coordinates must be finite and have magnitude < 2**40')
    return images


def bin_atoms(fractional,origin,scale,bins):
    """Fuse bin arithmetic after the caller has validated fractional coordinates."""
    if (not _supported(fractional)
            or any(type(x) is not np.ndarray or x.shape!=(3,) for x in (origin,scale,bins))
            or origin.dtype!=np.float64 or scale.dtype!=np.float64 or bins.dtype!=np.int64
            or not np.isfinite(origin).all() or not np.isfinite(scale).all()
            or np.any(bins<1) or math.prod(int(x) for x in bins)>min(np.iinfo(np.int32).max,max(1024,8*len(fractional)))):
        return None
    n=len(fractional)
    atom_bins=cp.empty((n,3),dtype=cp.int32);ids=cp.empty(n,dtype=cp.int64)
    counts=cp.zeros(math.prod(int(x) for x in bins),dtype=cp.int64)
    _bins(((n+127)//128,),(128,), (fractional,np.int64(n),
          *(np.float64(x) for x in origin),*(np.float64(x) for x in scale),
          *(np.int64(x) for x in bins),atom_bins,ids,counts))
    return atom_bins,ids,counts
