# PyDyn Examples

`dynamics/operator-compiler/run.py` demonstrates supported immutable pointwise CUDA programs and compares generated regions with independent kernels. It uses no private model. Run on a GPU with `python examples/dynamics/operator-compiler/run.py --steps 10`; the damping expression is a composition example, not an equilibrium thermostat.

For a small accelerated HotPP NVE/NVT/NPT run, use
[`hotpp_dynamics.py`](hotpp_dynamics.py). It accepts an eager trained model,
defaults to 20 steps with pauses, and writes thermodynamic data plus a final
structure. See the [quick-start tutorial](../docs/user_manual_zh.md#加速-hotpp-简明教程).

The optional [accelerated HotPP NVE example](hotpp_optimized_nve.py) accepts an
eager model and structure path. It is restricted to geometry-only NVE without
constraints or hooks.

Examples are grouped by capability first, with the simulated material or
model in the directory name. Primary entrypoints are always named `run.py`.
Auxiliary scripts keep purpose-specific names such as `convert.py`.

## Minimize

- [minimize/atomic-fire](minimize/atomic-fire/README.md): variable-cell
  atomic relaxation of diamond carbon.
- [minimize/spin-fire-vse2](minimize/spin-fire-vse2/README.md): spin-only
  FIRE relaxation of VSe2.

## Dynamics

- [nep_parallel.py](nep_parallel.py) runs independent fixed-cell NEP replicas
  on one GPU with a shared native force batch.
- [dynamics/nvt-nhc-hotpp-carbon](dynamics/nvt-nhc-hotpp-carbon/README.md):
  NVT Nose-Hoover-chain dynamics with a HOTPP carbon model.
- [dynamics/npt-emt-3d-hydro](dynamics/npt-emt-3d-hydro/README.md):
  lightweight EMT directional NPT examples, defaulting to 3D hydrostatic
  pressure.
- [dynamics/npt-hotpp-2d-nonhydro-graphite](dynamics/npt-hotpp-2d-nonhydro-graphite/README.md):
  HOTPP graphite slab under nonhydrostatic in-plane pressure with the vacuum
  direction fixed.

## Spin

- [spin/llg-vse2](spin/llg-vse2/README.md): VSe2 spin dynamics with LLG.
- [spin/heisenberg-smoke](spin/heisenberg-smoke/README.md): small
  Heisenberg/LLG smoke example for fast magnetic interface checks.
- [spin/tspin-nvt](spin/tspin-nvt/README.md): fixed-lattice canonical-spin NVT
  example with an onsite Landau/quartic Hamiltonian.
- [spin/tspin-nvt-vse2](spin/tspin-nvt-vse2/README.md): real-model 100 K TSPIN
  NVT ordering and long-time stability validation for VSe2.
- [spin/tspin-nvt-landau-heisenberg](spin/tspin-nvt-landau-heisenberg/README.md):
  analytic Landau ground state and 3D Heisenberg critical-point benchmarks.
- [spin/mc-landau-heisenberg](spin/mc-landau-heisenberg/README.md): standalone
  variable-length and fixed-length magnetic Metropolis Monte Carlo with
  analytic and TSPIN comparison diagnostics.
- [spin/mc-heisenberg-spirit-paper](spin/mc-heisenberg-spirit-paper/README.md):
  fixed-length simple-cubic Heisenberg MC compared with the published Spirit
  critical-temperature and Binder-crossing benchmark, without a Spirit
  dependency.
- [spin/tspin-mc-hybrid](spin/tspin-mc-hybrid/README.md): fixed-lattice TSPIN
  NVT with periodic Cartesian-spin Monte Carlo updates.

## Assets

Shared input files live under `assets/` so examples do not duplicate model
weights or material structures.
