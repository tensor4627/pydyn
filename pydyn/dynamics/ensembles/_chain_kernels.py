"""Device-resident serial recurrences for small FP64 thermostat chains.

The surrounding operator still owns validation, splitting and momentum scaling.
Keep noncontiguous/non-FP64 extension arrays on the reference CuPy path.
"""
import cupy as cp


def compatible(*arrays):
    return all(isinstance(a, cp.ndarray) and a.dtype == cp.float64
               and a.flags.c_contiguous and a.device.id == cp.cuda.runtime.getDevice()
               for a in arrays)


_SOURCE = r'''
__device__ void kick(double* p, const double* mass, int j,
                     double kinetic, double dof, double kt, double dt) {
    double scale = exp(-(dt / 4.0) * p[j+1] / mass[j+1]);
    p[j] *= scale;
    double force = j == 0 ? kinetic - dof * kt : p[j-1]*p[j-1]/mass[j-1] - kt;
    p[j] += (dt / 2.0) * force;
    p[j] *= scale;
}
extern "C" __global__ void chain_step(double* q, double* p, const double* mass,
    const double* kinetic, double* factor, int n, double dof, double kt, double dt) {
    double ke = kinetic[0];
    for (int j=n-1; j>=0; --j) kick(p, mass, j, ke, dof, kt, dt);
    for (int j=0; j<=n; ++j) q[j] += dt * p[j] / mass[j];
    double scale = exp(-dt * p[0] / mass[0]);
    ke *= scale * scale;
    factor[0] = scale;
    for (int j=0; j<n; ++j) kick(p, mass, j, ke, dof, kt, dt);
}
extern "C" __global__ void barostat_step(double* q, double* p, const double* mass,
    double* box_p, const double* w, int n, int count, double dof, double kt, double dt) {
    double ke = 0.0;
    for (int k=0; k<count; ++k) ke += box_p[k]*box_p[k]/w[k];
    for (int j=n-1; j>=0; --j) kick(p, mass, j, ke, dof, kt, dt);
    for (int j=0; j<=n; ++j) q[j] += dt * p[j] / mass[j];
    double scale = exp(-dt * p[0] / mass[0]);
    ke = 0.0;
    for (int k=0; k<count; ++k) {
        box_p[k] *= scale;
        ke += box_p[k]*box_p[k]/w[k];
    }
    for (int j=0; j<n; ++j) kick(p, mass, j, ke, dof, kt, dt);
}
'''

# Lazy compilation, current CuPy stream; no global synchronization or host copies.
_chain = cp.RawKernel(_SOURCE, 'chain_step', options=('--fmad=false',))
_barostat = cp.RawKernel(_SOURCE, 'barostat_step', options=('--fmad=false',))


def chain_step(thermostat, kinetic, n, dof, kt, dt):
    factor = cp.empty((), dtype=cp.float64)
    _chain((1,), (1,), (thermostat.eta, thermostat.p_eta, thermostat.Q,
                       kinetic, factor, int(n), float(dof), float(kt), float(dt)))
    return factor


def barostat_step(barostat, n, kt, dt):
    _barostat((1,), (1,), (barostat.xi, barostat.p_xi, barostat.R,
                          barostat.box_p, barostat.W, int(n), int(barostat.box_p.size),
                          float(barostat.pressure_dof), float(kt), float(dt)))
