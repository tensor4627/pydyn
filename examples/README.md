# PyDyn Examples

For Python assembly and periodic callbacks, open the [MD frontend notebook](notebooks/md_frontend.ipynb). Run All uses a generated Cu/EMT example in a GPU kernel with PyDyn. The optional NEP profile also requires standalone pyGAS and the original model artifacts. See the [frontend reference](../docs/python_frontend_zh.md).

For native NEP + a Python-defined CV umbrella, use
[`nep_sampling.py`](nep_sampling.py). All scientific settings are explicit;
the script runs biased NVE and saves the MD and sampling state in `checkpoint.pt`. See the
[sampling user manual](../docs/user_manual.md#native-pygas-sampling).

For independent fixed-cell NEP trajectories on one GPU, run
[`nep_parallel.py`](nep_parallel.py) with a structure, model, and native
NEP library. The runner writes a final structure for each trajectory.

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

- [dynamics/npt-hotpp-hhe](dynamics/npt-hotpp-hhe/README.md)
  runs isotropic H–He NPT with resident HotPP Flash, separate equilibration
  and production output, and full-step checkpoints across jobs.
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

`dynamics/operator-compiler/run.py` demonstrates freely composed pointwise operators, prints generated CUDA regions, and compares fused execution against independent kernels. Run on a GPU with `python examples/dynamics/operator-compiler/run.py --steps 10`; no private model is needed. The damping operator is a composition example, not an equilibrium thermostat.

- [Two-path thermodynamic integration](dynamics/ti-hotpp-ufm-window/README.md):
  fixed-lambda NVT windows with an external eager HotPP model, raw component
  observables, provenance checks and free-energy analysis.
