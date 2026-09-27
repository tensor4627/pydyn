"""One device scan/status read for finite geometry, metadata and Verlet motion."""
import cupy as cp

reduce_status = cp.ReductionKernel('uint32 flags', 'uint32 status', 'flags',
                                   'a | b', 'status = a', '0', 'pydyn_reduce_neighbor_status')

scan_state = cp.ElementwiseKernel(
    'raw float64 r, raw float64 h, raw float64 checked_h, raw float64 ref_r, '
    'raw Z z, raw Z ref_z, bool have_cell, bool have_ref, float64 threshold2',
    'uint32 status', r'''
    status = 0;
    double distance2 = 0.0;
    for (int k=0; k<3; ++k) {
        double x = r[3*i+k];
        if (!isfinite(x)) status |= 1;
        if (have_ref) {
            double d = x-ref_r[3*i+k];
            distance2 += d*d;
        }
    }
    if (have_ref && z[i] != ref_z[i]) status |= 2;
    if (have_ref && distance2 >= threshold2) status |= 4;
    if (i==0) for (int k=0; k<9; ++k) {
        if (!isfinite(h[k])) status |= 1;
        if (!have_cell || h[k] != checked_h[k]) status |= 8;
    }
    ''', 'pydyn_verlet_state_checks', options=('--fmad=false',))
