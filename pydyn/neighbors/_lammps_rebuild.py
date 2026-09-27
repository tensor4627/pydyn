"""LAMMPS corner-motion skin rule for explicit-image Verlet candidates.

The rule follows Neighbor::check_distance, not LAMMPS's search implementation:
https://github.com/lammps/lammps/blob/develop/src/neighbor.cpp
Small periodic cells retain the affine bound because multiple ghost images can
move by more than one box-corner displacement. Mixed-PBC cells also retain that
bound: nonperiodic fractional coordinates need not lie inside the cell.
State uses a fixed zero cell origin.
"""
from itertools import product

import cupy as cp
import numpy as np

_CORNERS = np.asarray(list(product((0., 1.), repeat=3)))


def corner_motion(reference, current):
    """Skin consumed by the two lo/hi corners or two largest triclinic motions."""
    delta = current - reference
    if (np.array_equal(reference, np.diag(np.diag(reference)))
            and np.array_equal(current, np.diag(np.diag(current)))):
        return float(np.linalg.norm(np.diag(delta)))  # zero-origin lo corner is stationary
    lengths = np.linalg.norm(_CORNERS @ delta, axis=1)
    return float(np.partition(lengths, -2)[-2:].sum())


def single_image_cell(box, pbc, radius):
    """A sufficient domain for the unamplified corner bound, not a restriction on search."""
    if not pbc.any():
        return True
    heights = 1. / np.linalg.norm(np.linalg.inv(box), axis=0)
    return bool(np.all(heights[pbc] > 2*radius))


displacement_expired = cp.ElementwiseKernel(
    'raw float64 r, raw float64 ref_r, raw int64 winding, '
    'raw float64 h, raw float64 ref_h, float64 threshold2', 'bool expired', r'''
    double distance2 = 0.0;
    for (int k=0; k<3; ++k) {
        // Compare in the cell image chosen at the last build. Do not wrap each
        // new position: that would conceal motion by whole lattice vectors.
        double d = r[3*i+k] - ref_r[3*i+k];
        for (int a=0; a<3; ++a)
            d -= (double)winding[3*i+a] * (h[3*a+k] - ref_h[3*a+k]);
        distance2 += d*d;
    }
    expired = distance2 >= threshold2;
    ''', 'pydyn_lammps_displacement', options=('--fmad=false',))
