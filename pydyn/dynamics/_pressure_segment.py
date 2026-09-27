"""Capture the existing pressure drive with stable CuPy BLAS/LU resources."""
import cupy as cp
import numpy as np
from ..constants import Constants
from ._resident_execution import CapturedSegment
from .ensembles import _drive_kernels, _work_kernels


def capture_drive(sim,module,op,dt,state,dummy,virial):
    from .ensembles.barostat import CELL_COMPONENTS, COUPLING_COMPONENTS
    from cupyx import geterr
    if cp.__version__!='13.6.0' or not _work_kernels._KNOWN_LU or geterr()['linalg']!='ignore':
        raise RuntimeError('Pressure capture requires verified CuPy FP64 LU interface')
    blas = module.CaptureBlas()
    lu,piv,info = cp.empty((3,3)),cp.empty(3,dtype=cp.int32),cp.empty((),dtype=cp.int32)
    addresses = cp.asarray([lu.data.ptr],dtype=cp.uintp)
    stress = cp.zeros(6)
    source = _drive_kernels._update.code.replace(
        'double tx, double ty, double tz,\n double txy, double txz, double tyz','const double* target').replace(
        ' const double target[6]={tx,ty,tz,txy,txz,tyz};','')
    dynamic = cp.RawKernel(source,'box_drive',options=('--fmad=false',))
    config = op.config
    active = sum(1<<CELL_COMPONENTS.index(c) for c in config.components)
    coupled = sum(1<<CELL_COMPONENTS.index(c) for c in COUPLING_COMPONENTS[config.couple])
    def drive(s):
        b = s.mttk_barostat
        velocity = s.p/s.m[:,None]
        raw = cp.empty((3,3))
        stream = cp.cuda.get_current_stream().ptr
        blas.kinetic(s.p.data.ptr,velocity.data.ptr,raw.data.ptr,s.N,stream)
        kinetic = raw*Constants.mv2_to_e
        cp.copyto(lu,s.box)
        blas.lu(addresses.data.ptr,piv.data.ptr,info.data.ptr,stream)
        work = b.static_external_work()
        if sim.conditions.target_stress_is_static and work is not None:
            gradient = cp.empty((3,3))
            _work_kernels._gradient((1,),(1,),(s.box,work.deviatoric_sigma,lu,piv,info,
                np.float64(work.hydrostatic_pressure),gradient))
            if not _drive_kernels.update(config,virial,kinetic,b.box_p,s.N,dt,gradient=gradient,physical=True):
                raise RuntimeError('Unsupported pressure drive capture')
        else:
            diag = cp.diag(lu)
            changes = cp.count_nonzero(piv!=cp.arange(1,4))+cp.count_nonzero(diag<0)
            signs = ((changes%2)*-2+1).astype(cp.float64)
            logdet = cp.log(cp.abs(diag)).sum()
            gradient = cp.abs(cp.where(info>0,0.,signs)*cp.exp(cp.where(info>0,-cp.inf,logdet)))
            dynamic((1,),(1,),(virial,kinetic,virial,gradient,b.box_p,np.int32(active),np.int32(coupled),
                np.int64(s.N),np.float64(dt),np.int32(1),np.int32(1),stress))
        return velocity,raw,kinetic,gradient
    segment = CapturedSegment(module,lambda:drive(dummy),lambda:drive(state))
    segment.resources = (blas,lu,piv,info,addresses,dynamic)
    segment.stress = stress
    return segment
