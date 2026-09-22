"""Capture-safe spin arithmetic; provider calls and random draws stay outside."""
import cupy as cp
import numpy as np
from .ensembles import nhc, _chain_kernels
from .ensembles.spin import sib_transform

# Same recurrence with kT supplied from the current step's device parameters.
_SOURCE = _chain_kernels._SOURCE.replace(
    'int n, double dof, double kt, double dt, double kinetic_scale) {',
    'int n, double dof, const double* params, double dt, double kinetic_scale) {\n double kt=params[1];').replace(
    'int n, int count, double dof, double kt, double dt) {',
    'int n, int count, double dof, const double* params, double dt) {\n double kt=params[1];')
_chain = cp.RawKernel(_SOURCE, 'chain_step', options=('--fmad=false',))
_barostat = cp.RawKernel(_SOURCE, 'barostat_step', options=('--fmad=false',))


def canonical_flow(spin, indices, dt, forces=None):
    if forces is None:
        spin.spins[indices] += dt * spin.momenta[indices] / spin.inertias[indices, None]
    else:
        spin.momenta[indices] += dt * forces[indices]


def canonical_chain(spin, thermostat, indices, op, dt, parameters):
    keep = []
    for _ in range(op.tloop):
        for coefficient in nhc.FOURTH_ORDER_COEFFS:
            # Recompute the original compact active-row reduction every substep.
            kinetic = cp.sum(spin.momenta[indices]**2 / spin.inertias[indices, None])
            factor = cp.empty((), dtype=cp.float64)
            _chain((1,), (1,), (thermostat.eta, thermostat.p_eta, thermostat.Q,
                kinetic, factor, np.int32(op.tchain), np.float64(spin.degrees_of_freedom),
                parameters, np.float64(coefficient*dt/op.tloop), np.float64(1.)))
            spin.momenta[indices] *= factor
            keep.extend((kinetic, factor))
    return keep


def pressure_chain(chain, op, dt, parameters):
    for _ in range(op.ploop):
        for coefficient in nhc.FOURTH_ORDER_COEFFS:
            _barostat((1,), (1,), (chain.xi, chain.p_xi, chain.R, chain.box_p, chain.W,
                np.int32(op.pchain), np.int32(chain.box_p.size), np.float64(chain.pressure_dof),
                parameters, np.float64(coefficient*dt/op.ploop)))


def sib_factors(spin, op, dt, parameters, drift, noise_factor):
    cp.copyto(drift, op.drift_base * spin.inv_magnitude * dt)
    cp.copyto(noise_factor, op.noise_base * cp.sqrt(spin.inv_magnitude * parameters[1] * dt))


def sib_update(original, direction, field, noise, drift, noise_factor, alpha, output, predictor):
    omega = drift[:, None] * (field + cp.cross(direction, field) * alpha) + noise_factor[:, None] * noise
    updated = sib_transform(original, omega)
    cp.copyto(output, (updated + original)/2 if predictor else updated)
    return omega, updated
