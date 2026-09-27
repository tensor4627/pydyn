"""Static-work gradient fusion with the same CuPy pivoted LU factorization."""
import inspect
from numbers import Real
import numpy as np
import cupy as cp
from cupy.linalg import _decomposition
from cupyx import geterr

_LU = getattr(_decomposition, '_lu_factor', None)
try:
    _KNOWN_LU = tuple(inspect.signature(_LU).parameters) == ('a_t', 'dtype')
except (TypeError, ValueError):
    _KNOWN_LU = False

_gradient=cp.RawKernel(r'''extern "C" __global__ void work_gradient(
 const double* h, const double* sigma, const double* lu, const int* piv,
 const int* info, double pressure, double* out) {
 double determinant=0.0;
 if(info[0]<=0) {
  double x=log(fabs(lu[0])),y=log(fabs(lu[4])),z=log(fabs(lu[8]));
  int changes=(piv[0]!=1)+(piv[1]!=2)+(piv[2]!=3)+(lu[0]<0)+(lu[4]<0)+(lu[8]<0);
  determinant=__dmul_rn((changes%2)?-1.0:1.0,exp(__dadd_rn(__dadd_rn(x,y),z)));
 }
 double hydro=__dmul_rn(pressure,determinant);
 double tmp[9];
 for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
  double value=0.;
  for(int k=0;k<3;++k) value=__fma_rn(h[3*k+i],sigma[3*k+j],value);
  tmp[3*i+j]=value;
 }
 for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
  double value=0.;
  for(int k=0;k<3;++k) value=__fma_rn(tmp[3*i+k],h[3*k+j],value);
  out[3*i+j]=__dadd_rn(__dmul_rn(hydro,i==j?1.:0.),value);
 }
}''','work_gradient')

def gradient(work, box):
    """Return owned FP64 output, or None for generic/error-checking paths.

    Only the known transposed LU interface is used. Its factors, pivots and
    singular status are retained; no cofactor determinant or pressure shortcut.
    """
    from .barostat_work import StaticExternalWork
    if (type(work) is not StaticExternalWork or not _KNOWN_LU
            or getattr(_decomposition, '_lu_factor', None) is not _LU
            or geterr()['linalg'] != 'ignore'
            or not isinstance(work.hydrostatic_pressure, Real)):
        return None
    pressure=float(work.hydrostatic_pressure)
    if not np.isfinite(pressure):
        return None
    sigma=work.deviatoric_sigma
    device=cp.cuda.runtime.getDevice()
    if not all(type(a) is cp.ndarray and a.dtype==cp.float64 and a.shape==(3,3)
               and a.flags.c_contiguous and a.device.id==device for a in (box,sigma)):
        return None
    packet=_LU(box,np.dtype('float64'))
    if not isinstance(packet,tuple) or len(packet)!=3:
        return None
    lu,piv,info=packet
    for array,shape,dtype in ((lu,(3,3),cp.float64),(piv,(3,),cp.int32),(info,(),cp.int32)):
        if (type(array) is not cp.ndarray or array.shape!=shape or array.dtype!=dtype
                or not array.flags.c_contiguous or array.device.id!=device):
            return None
    result=cp.empty((3,3),dtype=cp.float64)
    _gradient((1,),(1,),(box,sigma,lu,piv,info,np.float64(pressure),result))
    return result
