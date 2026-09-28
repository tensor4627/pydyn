"""Fuse built-in stress components, MTK correction and cell-momentum packing."""
from numbers import Real
from collections.abc import Mapping
import numpy as np
import cupy as cp
from .barostat import BarostatConfig, CELL_COMPONENTS, COUPLING_COMPONENTS


def dynamic_source():
    """Transform only the exact checked built-in pressure kernel layout."""
    source = _update.code
    substitutions = (
        ('double tx, double ty, double tz,\n double txy, double txz, double tyz',
         'const double* target'),
        (' const double target[6]={tx,ty,tz,txy,txz,tyz};', ''),
    )
    for original, replacement in substitutions:
        if source.count(original) != 1:
            raise RuntimeError('Unsupported pressure kernel source layout')
        source = source.replace(original, replacement, 1)
    return source

_update = cp.RawKernel(r'''extern "C" __global__ void box_drive(
 const double* total, const double* kinetic, const double* gradient,
 const double* volume, double* p, int active, int coupled, long long n,
 double dt, int dynamic, int physical, double tx, double ty, double tz,
 double txy, double txz, double tyz) {
 const int rows[6]={0,1,2,0,0,1}, cols[6]={0,1,2,1,2,2};
 const double target[6]={tx,ty,tz,txy,txz,tyz};
 double drives[6];
 double correction=0.0; int normals=0;
 for(int k=0;k<3;++k) if(active & (1<<k)) {
   correction += kinetic[3*k+k]; ++normals;
 }
 if(normals) correction /= (double)(normals*n);
 for(int k=0;k<6;++k) if(active & (1<<k)) {
   int a=3*rows[k]+cols[k], b=3*cols[k]+rows[k];
   double va = physical ? total[a] + kinetic[a] : total[a];
   double vb = physical ? total[b] + kinetic[b] : total[b];
   double d=k<3 ? va : 0.5*(va+vb);
   double external=dynamic ? volume[0]*target[k] :
       (k<3 ? gradient[a] : 0.5*(gradient[a]+gradient[b]));
   d -= external;
   if(k<3) d += correction;
   drives[k]=d;
 }
 if(coupled) {
   double sum=0.0; int count=0;
   for(int k=0;k<3;++k) if(coupled & (1<<k)) {sum+=drives[k];++count;}
   double average=sum/(double)count;
   for(int k=0;k<3;++k) if(coupled & (1<<k)) drives[k]=average;
 }
 int index=0;
 for(int k=0;k<6;++k) if(active & (1<<k)) {
   p[index] += dt*drives[k]; ++index;
 }
}''', 'box_drive', options=('--fmad=false',))


_COMPONENT_VALUES = BarostatConfig.component_values
_COUPLED_VALUES = BarostatConfig.coupled_values


def builtin_components(config):
    return (type(config) is BarostatConfig
            and getattr(config.component_values, '__func__', None) is _COMPONENT_VALUES
            and getattr(config.coupled_values, '__func__', None) is _COUPLED_VALUES)


def update(config, total, kinetic, box_p, n, dt, *, gradient=None, volume=None,
           target=None, physical=False):
    """Return False without writes for unsupported configuration or storage.

    With physical=True the first tensor is physical virial. Its elementwise
    addition to kinetic virial precedes component extraction, without FMA.
    The default accepts an already-added total for reference callers.
    """
    if (not builtin_components(config) or n < 1
            or config.components != tuple(c for c in CELL_COMPONENTS if c in config.components)
            or not config.components or config.couple not in COUPLING_COMPONENTS):
        return False
    coupled=COUPLING_COMPONENTS[config.couple]
    if not all(c in config.components for c in coupled):
        return False
    dynamic=gradient is None
    arrays=(total,kinetic,box_p,volume if dynamic else gradient)
    device=cp.cuda.runtime.getDevice()
    if not all(type(a) is cp.ndarray and a.dtype==cp.float64 and a.flags.c_contiguous
               and a.device.id==device for a in arrays):
        return False
    if total.shape!=(3,3) or kinetic.shape!=(3,3) or box_p.shape!=(len(config.components),):
        return False
    if (dynamic and volume.shape!=()) or (not dynamic and gradient.shape!=(3,3)):
        return False
    values=[0.]*6
    if dynamic:
        if not isinstance(target, Mapping):
            return False
        for c in config.components:
            if c not in target or not isinstance(target[c],Real):
                return False
            values[CELL_COMPONENTS.index(c)]=float(target[c])
    active=sum(1<<CELL_COMPONENTS.index(c) for c in config.components)
    coupling=sum(1<<CELL_COMPONENTS.index(c) for c in coupled)
    _update((1,),(1,), (total,kinetic,total if dynamic else gradient,
        volume if dynamic else total,box_p,np.int32(active),np.int32(coupling),
        np.int64(n),np.float64(dt),np.int32(dynamic),np.int32(physical),*(np.float64(x) for x in values)))
    return True
