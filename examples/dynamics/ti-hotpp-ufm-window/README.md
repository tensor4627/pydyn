# Absolute free energy by two-path thermodynamic integration

Molecular dynamics samples a Hamiltonian, not a partition function, so an
absolute free energy is not directly measurable. **Thermodynamic integration**
(TI) connects the system of interest to one whose free energy is known, and
integrates the derivative of the Hamiltonian along the artificial path between
them:

```
dF = integral_0^1 <dH/dlambda>_lambda dlambda
```

The average is taken **at fixed lambda**, so every lambda is an independent
simulation. This directory runs one window per process and combines them
afterwards.

## The two paths

| path | Hamiltonian | integrand `dH/dlambda` | goes from → to |
|---|---|---|---|
| `reference` | `K + lambda U_ref` | `U_ref` | ideal gas → reference fluid |
| `coupling` | `K + (1-lambda) U_ref + lambda U_target` | `U_target - U_ref` | reference fluid → target |

Each path starts at `lambda = 0` on a system with a **known** free energy and
ends at `lambda = 1` at the next one, so the contributions add:

```
F_target = F_ideal + dF_reference + dF_coupling
```

`U_ref` is the Uhlenbeck-Ford potential, whose zero-distance divergence is
logarithmic and whose reference path starts at an ideal gas. `U_target` is an
eager H--He HotPP checkpoint supplied with `--model-file`; keep weights outside
the repository. The first-generation test fit used during development is not a
validated potential for physical free-energy results.

### Why this lambda direction

Running the coupling path the other way round (`lambda = 0` on the target,
`lambda = 1` on the reference) is equally valid physics and gives the same
number — it is the same path traversed backwards. It makes the last term a
**subtraction** instead. That sign sits *outside* both integrals, so no internal
check can catch it: the two quadratures still agree, the endpoints still agree,
and a second implementation still agrees, because they all validate the pieces
rather than the final assembly. Choosing the direction where every term adds
removes the trap.

### Why the integrand is a difference of raw energies

`mixed.results["potential_energy"]` is the *weighted* total actually used for
dynamics. The integrand is not that; it is `U_target - U_ref`, built from the
**unweighted** components:

```python
mixed.component_result("target", "potential_energy")     # U_target
mixed.component_result("reference", "potential_energy")  # U_ref
```

Dividing the weighted total back apart would lose all significance near the
endpoints, where one weight approaches zero. Components are evaluated even at
zero weight for exactly this reason. The runner enables `retain_component_energy=True` so force requests also
retain unscaled energies for its observer. Component outputs are owned snapshots
synchronised with the mixed packet.

## Running

One process per window, per path. Six windows per path is the default grid.

```bash
cd examples/dynamics/ti-hotpp-ufm-window

MODEL=/path/to/eager-h-he-best.pt

for i in 0 1 2 3 4 5; do
  python run.py --path reference --window $i --model-file "$MODEL" --outdir outputs
  python run.py --path coupling  --window $i --model-file "$MODEL" --outdir outputs
done

python integrate.py outputs
```

Each window writes `outputs/<path>_win<i>.tsv` (per-sample raw energies and
`dH/dlambda`) and a `.json` sidecar with the metadata `integrate.py` needs.
The runner refuses to overwrite an existing window; use a fresh output
directory for a rerun. Each metadata file records the input structure and target
model SHA-256 hashes, which the integrator compares across all windows.
The runner derives a distinct random seed from the base `--seed`, path and
window index; the integrator rejects repeated seeds. Distinct seeds alone do
not establish equilibration or independent samples: check autocorrelation and
block-length sensitivity for every window.

`run.py` runs three phases:

1. **prepare** — the reference alone, which fluidises the starting lattice. A
   perfect lattice is not a configuration the target potential was fitted for,
   and switching the target on inside it produces enormous forces.
2. **equilibrate** — the window's own Hamiltonian, discarded.
3. **production** — the window's Hamiltonian, sampled.

Each leg places its windows on the grid `lambda_grid.py` gives it: `squared`
for the reference leg and `cosine` for the coupling leg. These place extra
nodes near the presumed regions of high curvature. The curvature has not been
established for an arbitrary supplied HotPP checkpoint; inspect the measured
integrands and compare a finer grid. `lambda_grid.py` keeps runner and
integrator on the same nodes.

## What `integrate.py` checks, and what it does not

It refuses to combine windows that disagree on atom count, volume, prescribed
temperature, reference parameters or run cadence, and it rejects a truncated
sample series. It normalises every window by the **prescribed** temperature, not
by each sample's instantaneous kinetic temperature.

Every window must retain at least two production samples and form at least
two nonempty blocks. The analyser rejects undefined or nonfinite block
means and standard errors before reporting a free energy, and identifies
the offending window. This minimum only makes the error estimate defined;
it does not establish independent samples or statistical convergence.

It reports **two** quadratures — a trapezoid in `lambda` and one over the
transformed `s = sqrt(lambda)` grid (which is uniform only for the squared
grid). They are different sums of the same data. Their disagreement motivates
a finer-grid calculation.

Their difference is **neither a bound nor an error bar**: both rules use the
same nodes, so a steep region that neither resolves can be invisible. Compare
the same system at a finer `nwin` and test block-length sensitivity.

It does **not** claim convergence. The number it prints is a demonstration of
the bookkeeping. Choosing a reference that makes the path smooth, choosing how
long to sample, and choosing the `lambda` grid require measured convergence
checks for the particular target potential.

It also refuses to combine windows whose recorded temperature or mass disagrees
with what the analysis was asked for, and it derives each path's sign from the
`known_end` field the runner wrote rather than assuming one. Both are recorded
per window precisely because neither is visible in the numbers themselves.

## What the number is, and what it is not

`F_target` is a **classical, fixed-(N, V, T) Helmholtz free energy per atom, of
the target model, in the thermodynamic-limit Stirling convention, relative to
that model's energy zero.** In particular:

- **It is not exact at finite N.** The ideal-gas term is
  `ln(rho*Lambda^3) - 1`; the exact canonical correction is
  `ln(N!)/N - ln(N) + 1`, which `integrate.py` prints alongside. That is
  0.0167 kT/atom at the shipped N = 216.
- **It is not Gibbs free energy.** The cell is fixed, so no `PV` term enters.
- **It is not a quantum-nuclear free energy**, and it carries no convention for
  nuclear-spin or electronic degeneracy. It is a free energy of one classical
  Hamiltonian.
- **It is not a formation or mixing free energy**; the ideal-gas reference is a
  single pure species at the same density and temperature.

Two further conventions are worth stating because they move the absolute number
without moving the integral:

- The reference potential uses a **shifted finite cutoff**
  (`r < cutoff`, zero outside), so the energy is continuous at `r_c`. Its force
  has a step there, as in LAMMPS `pair_style ufm` with `pair_modify shift yes`.
- One-component systems only. A mixture needs species-specific thermal
  wavelengths and the corresponding indistinguishability terms; the single-mass
  `ln(rho*Lambda^3)` above silently describes a different gas.

For a LAMMPS cross-check, distinguish its UFM `scale` parameter from a
Hamiltonian scaling. In the tested 11 Feb 2026 source, `fix adapt` on UFM
`scale` multiplies forces but leaves the reported pair energy unchanged; pairing
it with `compute ti` therefore gives the wrong fixed-lambda energy derivative.
For an unshifted fixed-configuration check, adapt UFM `epsilon` instead and
compare both the scaled energy and `compute ti` derivative. The PyDyn windows
scale energies, forces and virials together through the combination model.

## Files

| file | role |
|---|---|
| `run.py` | one fixed-lambda window |
| `integrate.py` | combine the windows into `F_target` |
| `lambda_grid.py` | where the windows sit on [0, 1]; imported by both of the above |
| `hydrogen216.lammps-data` | 216-atom H cell, cubic lattice at 3.373837 A^3/atom |
| `--model-file` | external eager H--He checkpoint for `OptimizedMiaoForceModel` |

The cell edge (8.999 A) is why the reference uses `sigma = 0.95` and
`cutoff = 3.8`: a periodic half neighbour list needs the box edge above twice
the neighbour radius plus the skin. `run.py` checks this rather than trusting it.
