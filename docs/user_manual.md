# PyDyn User Manual

English | [中文](user_manual_zh.md)

An optional [accelerated HotPP NVE example](../examples/hotpp_optimized_nve.py)
is available for geometry-only runs without constraints or hooks. Use the
standard ensembles for NVT/NPT, and include virial in HotPP runtime properties
when pressure is required.

PyDyn is a CuPy/CUDA dynamics, Monte Carlo, and minimization framework for atomic,
cell, and spin degrees of freedom. It is currently a research-code style
project: examples are the best starting point, and the public API is still
being tightened.

## Independent NEP replicas on one GPU

Create `NEPBatch(model_file, states, library=..., skin=0.3)` and give each
trajectory its corresponding provider from `batch.models`. Construct ordinary
`Simulation` instances with `ForceEvaluator.from_model(provider)` and use
`ParallelSimulation(simulations, batch).run(nsteps)` to advance the group.

The group supports fixed-cell Velocity-Verlet NVE and Nose–Hoover or Berendsen
NVT. Replicas must share an operator layout and timestep, and start at the same
completed step and time. Neighbor services, thermostat state and outputs belong
to each trajectory. Cells and atom counts may differ across replicas. Restore
every replica from a fresh state after a partial group failure.

[The `nep_parallel.py` example](../examples/nep_parallel.py) runs independent
replicas with explicit model, structure, temperatures and output paths. The
`tools.benchmark_parallel` module measures complete MD steps against sequential
execution on the same GPU.

## Explicit accelerated dynamics

After constructing a `Simulation`, call `sim.prepare()` to enable instance-local operator dispatch and supported NPT/thermostat CUDA fragments. `sim.prepare(backend="device")` requests the experimental resident operator loop; the returned report distinguishes complete `resident` execution, `hybrid` execution with checked Python boundaries, and `fallback`. The default `auto` backend retains the prepared Python/CuPy path. `sim.prepare(optimize=False)` clears a plan. Preparation uses independent warmup arrays and does not advance an initialized trajectory.

The device route requires the optional native extension, a compatible CUDA/Torch build, supported built-in operators and providers, and FP64 device storage. Plain NEP runs do not load the sampling package. Unsupported custom operations keep explicit checked Python execution. Check the report and compare full steps against the ordinary path before interpreting speed measurements; native graph submissions are not kernel counts. Plans and graph pointers are not checkpoints, so prepare again after restoring a simulation.

Use `sim.attach(callback, interval=100)` for a callback after completed steps 100, 200, and so on. Registration and ordering are shared by ordinary, prepared and resident execution; there is no automatic step-zero call. Register callbacks before preparation or prepare again after changing them. Explicit supported schedules permit native batching up to the next callback.

The immutable `pydyn.dynamics.compiler` pointwise API can compose supported FP64 state expressions. The [model-free example](../examples/dynamics/operator-compiler/run.py) shows generated regions and compares them with independent kernels. Force requests, geometry publication, reductions and unknown callbacks remain boundaries. Generated coverage alone does not establish complete-step speedup.

## Accelerated HotPP quick start

Use a CUDA PyTorch/CuPy environment with ASE, PyDyn and HotPP's
`hotpp.inference.PreparedInference`. The accelerated adapter needs an **eager**
model saved with `torch.save(model.cpu().eval(), "model.eager.pt")` after loading
the correct trained weights. A `.ckpt` requires its original model configuration;
renaming a checkpoint or TorchScript file does not convert it. Legacy TorchScript
uses `MiaoForceModel`; comparisons require identical weights.

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nve --steps 20 --dt-fs 0.25 --outdir outputs/hotpp-nve
```

The example starts at 300 K with seed 1234 and newly sampled momenta, runs five
steps per chunk, and pauses one second between chunks. It writes `thermo.csv`
and `final.xyz`. First-call compilation/graph capture can take several minutes.
Use `--pause 0` for uninterrupted MD only after checking the model and timestep.
These defaults are a short-run starting point, not universal production settings.

- `--ensemble nve`: optimized Velocity-Verlet, energy/force graph.
- `--ensemble nvt --t-tau-ps 0.1`: standard Nosé-Hoover chain, same accelerated force backend.
- `--ensemble npt --pressure-gpa 0 --t-tau-ps 0.1 --p-tau-ps 1`: MTTK with coupled `xyz` cell and energy/force/virial graph.

Keep `torch.set_float32_matmul_precision("highest")`, FP64 PyDyn geometry, and a
full directed neighbor list with the model's physical cutoff. Skin affects
candidate reuse, not the potential cutoff. Runtime properties are fixed at graph
construction; NPT must include virial. Notify `simulation.invalidate_caches()`
after external state edits, and copy outputs retained across evaluations.

Validate a <=256-atom structure with:

```bash
python tests/gpu_checks/hotpp_consistency.py --model model.eager.pt \
  --structure small.xyz --output outputs/hotpp-check.json --steps 20 --pause 2
```

The checker compares ordinary/compiled inference, an eager FP64 oracle with
independent ASE neighbors, and stepwise NVE/NVT/NPT trajectories. Optional
`--torchscript model.script.pt` uses a real non-frozen legacy export and first
checks every state tensor against the eager model. Without it, the ordinary
adapter uses the same eager weights. This scope is ordinary short-range frozen
MiaoNet, not charge-conditioned, long-range or spin extensions. Short trajectory
agreement does not establish long-term stability or ensemble distributions.
See the [Chinese tutorial](user_manual_zh.md#加速-hotpp-简明教程) for API examples.

## Native GPUMD NEP

`NEPForceModel` evaluates ordinary NEP3/4/5 and ZBL potentials with GPUMD's
native CUDA kernels. Build the optional Linux/WSL library from an external
GPUMD checkout (CUDA `nvcc` required; use your GPU's architecture):

```bash
python tools/build_nep_backend.py --gpumd-source /path/to/GPUMD --arch 89
python examples/nep_nve.py --structure model.xyz --model nep.txt \
  --library build/nep/libpydyn_nep.so --steps 1000
```

```python
from pydyn import NEPForceModel, ForceEvaluator
from pydyn.dynamics import OptimizedVelocityVerlet

model = NEPForceModel("nep.txt", library="build/nep/libpydyn_nep.so", fixed_cell=True)
ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
```

`PYDYN_NEP_LIBRARY` can replace the `library` argument. Results are CuPy arrays:
total `potential_energy` (eV), `(N,3)` `forces` (eV/Å), and full `(3,3)` `virial`
(eV, `-volume * stress`). Coordinates must be contiguous FP64 CuPy arrays on the
current device. Use the legacy default CUDA stream. Force arrays borrow backend
storage and are overwritten by the next evaluation; copy them for history.

Ordinary calls now reuse the complete energy/force/virial packet for exactly
unchanged geometry, including across separate property requests. NPT updates
only changed metadata; unchanged species are not downloaded or remapped.
Rebuild with `tools/build_nep_backend.py` to also avoid type uploads on cell changes.
Existing libraries still work using the cached host type map. No sampling or
NPT script changes are needed. `publish_fresh_cache=True` additionally enables
ordinary reads to reuse `compute_fresh` outputs, at the cost of input snapshots.

With a rebuilt library, `neighbor_backend="auto"` selects PyDyn's image-aware
`VerletCudaNeighborList`; an older library falls back to GPUMD's internal search.
Select `neighbor_backend="pydyn"` to require the new interface, or `"gpumd"` for
the native reference. PyDyn supplies directed neighbors and periodic offsets;
GPUMD retains its radial/angular filtering and descriptor/energy/force kernels.
Rebuild the library after updating the bridge.

On the explicit `"gpumd"` route, `device_box=True` means the FP64 contiguous
CuPy cell, its inverse and the small-box expansion stay on the current GPU.
Check `model.uses_device_box`; old libraries automatically retain the host path.
`device_box=False` selects the host path for comparison. The GPU validates the
cell and returns five control integers (20 bytes) for errors, route selection and
neighbor-grid allocation; this is not a synchronization-free backend. PBC and
species transfer only when changed. Cell updates conservatively rebuild neighbors.

`fixed_cell=True` accelerates `compute_fresh` by promising unchanged species,
cell and PBC between ordinary `compute` calls. Keep its default `False` for NPT
or changing metadata. Notify the driver/integrator of external geometry edits.
Each model instance is single-device and must not be evaluated concurrently.
Charge/spin/temperature-dependent NEP and implicit `run.in`/DFT-D3 settings are
not supported. The linked GPUMD backend is GPL-3.0-or-later. See the
[developer contract](developer_manual.md#native-nep-backend).

Older libraries may write `neighbor.out`; rebuilt libraries disable that diagnostic
and its neighbor-count downloads. Model information is still printed when creating
an engine. The repository ignores legacy diagnostic files
and all `benchmarks/` outputs; use a separate run directory for generated files.
The PyDyn neighbor route validates finite coordinates and cells. The native
GPUMD route does not scan coordinates, and neither route scans all outputs for
NaN/Inf; check results as needed.

### Share neighbors between components

Construct every component first, then bind their declared requirements before
any evaluation or simulation initialization:

```python
from pydyn.neighbors import SharedNeighborList

# nep: NEPForceModel(..., neighbor_backend="pydyn")
# hotpp: an ordinary or prepared HotPP provider
neighbors = SharedNeighborList.bind({"nep": nep, "hotpp": hotpp}, skin=0.3)
# Keep the existing force composition and ForceEvaluator setup.
```

Add other providers as entries in that mapping. NEP and ordinary/prepared HotPP
expose `neighbor_request()`; opaque internal-neighbor backends are rejected.
Other components can participate by implementing the same request/list contract.
This changes neighbor ownership, not how physical forces are combined. The
sampling integration and its examples are developed separately on `sampling`.

The service builds one full candidate list at the largest requested cutoff plus
skin. It refreshes geometry once per distinct configuration, filters on GPU for
each cutoff/full-or-half request, and reuses identical views and CSR conversions.
Filtering reuses master distances and compacts each mask once. NEP reads CSR
directly, avoiding a repeated query and per-step capacity download.
Verlet safety checks govern rebuilding; "once" does not mean once for the whole
trajectory. Cell deformation, wrapping, PBC, atom count/order and species remain
part of correctness checks. Returned arrays are read-only by contract. Use one
service per trajectory and bind before running; incompatible sampling geometry
or capacity still raises an error rather than silently dropping neighbors.

The current PyDyn Verlet implementation still reads the small box/PBC on the
host for validation and deformation bounds, once per geometry refresh. The NEP
external interface itself needs no host box. Filtering, snapshots and native
layout conversion also cost time, so sharing is not automatically faster than
GPUMD. Widely separated cutoffs increase candidate memory; measure the actual
task before choosing one shared service versus separate groups.

### Neighbor rebuild default

The default `cell_policy` of `SharedNeighborList` and `VerletCudaNeighborList`
has changed from `"deformation"` to `"lammps"`. Large fully periodic cells use
the cell-corner motion skin bound; nonperiodic cells use Cartesian displacement.
Small cells, multiple-image domains and mixed PBC retain the affine safety
fallback. Pass `cell_policy="deformation"` explicitly to retain the previous
policy. Atom windings remain fixed at rebuild, so whole-cell motion is checked.

### Native fallback and failure recovery

Resident NVE/NVT does not require a pressure target. Captured pressure graphs
currently require the verified CuPy 13.6.0 FP64 LU interface. Other versions,
unknown interfaces and explicit linalg error checking retain checked Python/CuPy
execution; ordinary MD remains available.

A preparation preflight error, or an observer error after a complete step without
hooks, can be corrected before re-preparing. A failure inside a native or hybrid
step requires a new simulation restored from an independent checkpoint. Preparing
again cannot repair a partial step. Native counters count only steps that passed
commit validation; a failure does not roll back mutated arrays.

## Dynamics imports

Dynamics drivers, initializers, and ensembles are available from
`pydyn.dynamics`, alongside `pydyn.mc` and `pydyn.minimize`:

```python
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
```

This is a breaking import-path change. Update existing scripts using this map:

| Previous import | Current import |
| --- | --- |
| `from pydyn.simulation import Simulation` | `from pydyn.dynamics import Simulation` |
| `from pydyn.initializer import MaxwellBoltzmannDistribution` | `from pydyn.dynamics import MaxwellBoltzmannDistribution` |
| `from pydyn.ensembles.verlet import VelocityVerlet` | `from pydyn.dynamics import VelocityVerlet` |
| `from pydyn import Simulation, BarostatConfig` | `from pydyn.dynamics import Simulation, BarostatConfig` |

The old modules and top-level dynamics class exports have been removed without
compatibility forwarding. All former `pydyn.ensembles.*` implementation modules
now live under `pydyn.dynamics.ensembles.*`; class names and arguments are
unchanged. Shared objects such as `State`, `SimulationContext`, and
`ForceEvaluator` retain their current imports.

## Caching and external state edits

Standard ensembles automatically combine later property requests for the same
configuration and provider. Changes to actual inputs trigger recomputation;
momentum changes do not invalidate geometry-only potentials. Custom updaters
should return persistent changed fields from `update()`, such as `{"r"}` or
`{"spin.spins"}`. Return an empty set for no change; an omitted declaration
refreshes conservatively. Built-in MC updaters report accepted move changes.

After writing arrays outside Simulation, notify caches before the next step:

```python
sim.state.r[0, 0] += 0.01
sim.invalidate_caches({"r"})
# Unknown changes or model parameters not represented in cache keys:
sim.invalidate_caches()
```

For frequent potential-energy reads after fast MD steps, construct
`OptimizedMiaoForceModel` or `DPA4CForceModel` with `publish_fresh_cache=True`.
Ordinary reads can then reuse validated outputs. It defaults to false to avoid
snapshot copying and validation on every pure MD step. HotPP can reuse energy
already included in its runtime outputs; DPA4C requires `POTENTIAL_ENERGY` in
the fresh request to publish that energy. Reading energy after a force-only
request still computes missing energy. See the developer manual for custom op
planning contracts.

## Start Here

Install one CuPy package matching your CUDA runtime, then install PyDyn in
editable mode from the repository root. For CUDA 12.x:

```bash
pip install cupy-cuda12x
pip install -e .
```

Or use the matching optional extra:

```bash
pip install -e ".[cuda12]"
```

Check that only one CuPy package is installed:

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

Build the CUDA neighbor extension when needed:

```bash
python setup.py build_ext --inplace
```

Run the test suite on a machine with a working CuPy/CUDA environment:

```bash
python -m pytest -q
```

PyDyn does not use a NumPy fallback for runtime arrays. State arrays are CuPy
arrays; conversion to NumPy is reserved for boundary APIs such as ASE I/O.

## Example Map

Examples are grouped by capability. Each directory has a `run.py` entrypoint
and a short local README.

| Goal | Example | What It Exercises |
| --- | --- | --- |
| Atomic and cell minimization | [atomic-fire](../examples/minimize/atomic-fire/README.md) | FIRE relaxation of atomic positions plus cell vectors |
| Spin-only minimization | [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md) | FIRE relaxation of VSe2 spin directions |
| NVT dynamics | [nvt-nhc-hotpp-carbon](../examples/dynamics/nvt-nhc-hotpp-carbon/README.md) | Nose-Hoover-chain thermostat with HOTPP carbon |
| 3D NPT checks | [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md) | EMT directional NPT, including hydrostatic and anisotropic modes |
| 2D nonhydrostatic NPT | [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md) | In-plane graphite pressure with fixed vacuum direction |
| Spin dynamics | [llg-vse2](../examples/spin/llg-vse2/README.md) | LLG spin dynamics with the bundled VSe2 magnetic model |
| Magnetic smoke test | [heisenberg-smoke](../examples/spin/heisenberg-smoke/README.md) | Small Heisenberg/LLG interface check |
| Fixed-spin MC paper benchmark | [mc-heisenberg-spirit-paper](../examples/spin/mc-heisenberg-spirit-paper/README.md) | Multi-size comparison with the published Spirit Heisenberg MC result |

Short smoke commands:

```bash
python examples/minimize/atomic-fire/run.py --steps 20
python examples/minimize/spin-fire-vse2/run.py --steps 20
python examples/dynamics/nvt-nhc-hotpp-carbon/run.py --steps 20
python examples/dynamics/npt-emt-3d-hydro/run.py --mode iso --steps 20
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py --steps 20
python examples/spin/heisenberg-smoke/run.py --L 4 --steps 20
python examples/spin/llg-vse2/run.py 300 --steps 20
```

## Core Concepts

### State

`State` stores atomic data on the GPU:

- `r`: positions in Angstrom
- `p`: momenta in `amu * Angstrom / ps`
- `m`: masses in `amu`
- `box`: cell vectors in Angstrom
- `atomic_number`: element numbers
- `pbc`: periodic boundary flags
- extensions such as `spin`, `nh_thermostat`, and `mttk_barostat`

Typical construction uses ASE:

```python
from ase.io import read
from pydyn import State

atoms = read("structure.xyz")
state = State().from_atoms(atoms)
```

`state.volume` is `abs(det(state.box))` in Angstrom³, returned as a
zero-dimensional CuPy array (or `0.0` when no box is set). Individual neighbor
backends may still require a right-handed, nonsingular cell.

`SpinExtension.magnetic_moment` retains its historical name and returns the
**dimensionless normalized magnetization** `sum(spins) / sum(magnitude)`,
not a total moment in Bohr magnetons or a unit direction. It returns a zero
vector when the total magnitude is zero, and `None` before spins are populated.
For the total moment in Bohr magnetons, use `cp.sum(state.spin.spins, axis=0)`.
The fixed-spin representation sets direction and inverse magnitude to zero
for input magnitudes at or below `0.01` Bohr magnetons, while retaining those
magnitudes in the normalization denominator. ASE input must provide moment
vectors in `atoms.info["spin"]`.

`SpinMTTKNPT.get_spin_temperature` uses the same direction-based estimator as
`SpinExtension.get_spin_temperature`, including returning zero when its
denominator is near zero. Changing only the moment magnitudes in a
direction-only Heisenberg model does not rescale this diagnostic temperature.

### Context

`SimulationContext` stores thermodynamic targets and constraints. Pressure and
stress inputs may be supplied in `bar`, `GPa`, or `eV/A^3`; internally PyDyn
uses `eV/A^3`.

```python
from pydyn import SimulationContext, TargetStress
from pydyn.constraints import RemoveCOMMomentum

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 1.0, "y": -1.0}, unit="GPa"),
    constraints=[RemoveCOMMomentum()],
)
```

The resolved context computes particle thermal degrees of freedom after
constraints. This matters for temperature and Nose-Hoover thermostat masses.

### Force Evaluation

PyDyn routes force properties through `ForceEvaluator`. A single force model can
provide all properties:

```python
from pydyn import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel

force_evaluator = ForceEvaluator.from_model(EMTForceModel())
```

More advanced setups can route different properties to different providers via
`ForceRegistry`, for example atomic forces from an ML potential and spin torques
from a magnetic model. Canonical property names live in
[`pydyn/forces/properties.py`](../pydyn/forces/properties.py).

Only load HotPP model files from a trusted source: the optimized loader uses
Python object deserialization (`torch.load(weights_only=False)`). A checksum
can establish file identity, but does not make an untrusted model safe.

The default `HeisenbergForceModel` neighbor search uses Python pair loops with
O(N²) work and GPU scalar synchronization; use it for small smoke tests.
For larger systems, supply `VerletCudaNeighborList`, or `SmallCellNeighborList`
for periodic cells requiring explicit image enumeration, subject to each
backend's geometry requirements.

### Ensembles

An ensemble advances a `State` by one time step. Common choices:

- `VelocityVerlet`: NVE-like atomic dynamics.
- `NVTNoseHoover`: atomic NVT with a Nose-Hoover chain thermostat.
- `MTTKNPT`: LAMMPS-style directional NPT with selected cell components.
- `SpinLLG`: spin dynamics through LLG.

The `Simulation` driver owns initialization, stepping, time, step count, and
observer notification:

```python
from pydyn import SimulationContext
from pydyn.dynamics import Simulation, NVTNoseHoover, MaxwellBoltzmannDistribution

ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    context=SimulationContext(target_temp=300.0),
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(300.0)],
    ensemble=ensemble,
)
sim.run(10000)
sim.finalize()
```

`MaxwellBoltzmannDistribution` requires a finite, strictly positive temperature;
only `target_temp=None` falls back to the context. Zero, negative, nonfinite,
Boolean and string values are rejected before momenta are changed. It rescales
all `3N` sampled momentum components to `1.5 N kB T`; `Simulation` subsequently
applies constraints. With `RemoveCOMMomentum`, individual projected samples
need not have exactly the target temperature, but the ensemble mean does.
Using the reduced DOF before that projection would lower the mean temperature.

`NVTBerendsen` requires finite positive `t_tau` and target temperature. Its
per-step momentum scale is bounded to `[0.9, 1.1]`, including strong cooling
steps; this bound is applied before taking the square root.

Atomic initialization and LLG thermal noise use CuPy's global random stream.
Set `cp.random.seed(seed)` on the simulation device before initialization to
replay a run under the same software/device and random-draw order. Interleaving
other random draws changes that trajectory; independent per-simulation streams
are not currently provided.

### Minimization

Minimization uses degree-of-freedom adapters instead of ensembles. Choose the
active variables explicitly:

- `AtomDOF`: atomic positions.
- `CellDOF`: cell vectors.
- `SpinDOF`: spin directions.
- `CompositeDOF`: multiple adapters in one optimization.

```python
from pydyn import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization

dof = CompositeDOF(state, [AtomDOF(state), CellDOF(state)])
optimizer = FIRE(dt_start=0.005, dt_max=0.05)
driver = Minimization(dof, optimizer, force_evaluator, context)
driver.run(max_steps=2000, fmax=0.01)
```

See [atomic-fire](../examples/minimize/atomic-fire/README.md) and
[spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md).

## Directional NPT

NPT uses LAMMPS-style component names:

- normal components: `x`, `y`, `z`
- shear components: `xy`, `xz`, `yz`
- coupling modes: `none`, `xy`, `xz`, `yz`, `xyz`

Unlisted components remain fixed. This is important for 2D slabs: leave the
vacuum direction inactive so it cannot collapse.

Hydrostatic 3D NPT:

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 1.0, "y": 1.0, "z": 1.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig.iso(p_tau=1.0),
    force_evaluator=force_evaluator,
)
```

2D in-plane NPT with fixed vacuum:

```python
context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 2.0, "y": -2.0}, unit="GPa"),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(("x", "y"), "none", p_tau=0.5),
    force_evaluator=force_evaluator,
)
```

Examples:

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)

For slab systems, reported pressure is still normalized by the full 3D cell
volume, including the fixed vacuum thickness.

## Magnetic Monte Carlo

PyDyn provides a standalone Metropolis Monte Carlo driver and an updater that
can be embedded in `Simulation`. Version 0.1 changes magnetic degrees of
freedom only; atomic positions, momenta, species, cell, and atom count are
fixed.

Build the sampler from a move, energy adapter, target distribution, and seed:

```python
from pydyn import MonteCarlo, SimulationContext
from pydyn.forces import ForceEvaluator, MAGNETIC_ENERGY
from pydyn.mc import (
    CanonicalTarget,
    CartesianSpinMove,
    ForceEvaluatorEnergy,
    MetropolisSampler,
)

evaluator = ForceEvaluator.from_model(model)
sampler = MetropolisSampler(
    moves=[CartesianSpinMove(width=0.25)],
    energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
    target=CanonicalTarget(),
    seed=20260904,
)
mc = MonteCarlo(
    state=state,
    context=SimulationContext(target_temp=500.0),
    sampler=sampler,
)
mc.run(1000)
print(mc.step_count, mc.attempt_count, mc.acceptance_rate)
```

`CartesianSpinMove` adds a symmetric three-dimensional Gaussian displacement
and can change both direction and length. `SpinRotationMove(theta_max=...)`
draws uniformly from a spherical cap and preserves each selected site's
length. Both require active sites in `CanonicalSpinExtension`, leave spin
momenta unchanged, and use only the sampler-injected random generator.

One attempt is one proposal and acceptance decision. One sweep contains the
configured `attempts_per_sweep`; by default, the magnetic moves request one
attempt per active site. Neither attempts nor sweeps represent physical time.
The canonical target requires a finite, strictly positive static temperature.

The attempt-indexed random stream makes a chain reproducible from its initial
state, seed, move schedule, and move parameters. Save the physical `State`
together with `sampler.state_dict()`. Restore into a matching sampler with:

```python
sampler.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

Loading verifies the version, move names, normalized weights, move
configuration, counters, and restored state's current energy before the chain
continues. This is an in-memory serialization API; PyDyn does not yet define a
unified on-disk MC checkpoint format.

When the sampler is embedded in a `Simulation`, MD steps between MC updates
leave the sampler's cached energy stale, so a plain `sampler.state_dict()`
snapshot can fail the restore-time energy check. Save embedded checkpoints
through the updater, which refreshes the cached energy against the current
state before serializing:

```python
saved_sampler = updater.state_dict(simulation.state, simulation.conditions)
updater.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

The updater snapshot is versioned and records the cadence (`interval`,
`attempts`) next to the nested sampler state; restoring into an updater with
a different cadence is rejected. The nested sampler snapshot is available as
`saved_sampler["sampler"]` for direct `MetropolisSampler.load_state_dict`
use. Equivalently, pass the state and conditions to
`sampler.state_dict(simulation.state, simulation.conditions)`. The physical
clock (`step_count`, `time`) and the thermostat state live in the MD
checkpoint, not in the sampler snapshot.

For hybrid dynamics, add a step-boundary updater:

```python
from pydyn import MonteCarloUpdater
from pydyn.dynamics import Simulation

simulation = Simulation(
    state=state,
    context=context,
    dt=0.001,
    initializer=initializers,
    ensemble=ensemble,
    updaters=[
        MonteCarloUpdater(sampler=sampler, interval=100, attempts=64)
    ],
    observers=observers,
)
```

The updater runs after a complete MD step and before observers. It first
synchronizes the sampler energy with the MD-modified state. MC attempts do not
advance `Simulation.time` or `Simulation.step_count`; the next force evaluation
and the observers see accepted spin changes.

The correctness fallback recomputes total energy for every trial. A force
provider may supply an exact local `delta_energy`, as
`LandauHeisenbergForceModel` does for a single canonical spin, but local
differences are optional. Generic ML potentials can therefore be correct but
slow. There is no automatic step-size adaptation, cluster sampling, atomic
move, species exchange, volume move, semi-grand, GCMC, or NPT MC in this
version.

See [mc-landau-heisenberg](../examples/spin/mc-landau-heisenberg/README.md) and
[tspin-mc-hybrid](../examples/spin/tspin-mc-hybrid/README.md). The former
reports block standard errors and a multi-seed MC/TSPIN configurational
comparison; the latter keeps MD physical time separate from MC attempts.

## Observers And Outputs

Observer `interval` must be a positive integer. Boolean and floating-point
values are rejected at construction.

Observers receive either a `Simulation` or a `Minimization` driver.

Common observers:

- `TableLogger`: tab-separated scalar log file.
- `ConsoleLogger`: scalar log to stdout.
- `HistoryRecorder`: in-memory scalar history for diagnostics and tests.
- `StateValidator`: raises on NaN or Inf in selected state fields.
- `TrajectoryWriter`: append atomic configurations to an ASE-supported file.
- `CheckpointWriter`: overwrite a single-frame checkpoint.

Example:

```python
from pydyn import TableLogger, TrajectoryWriter, StateValidator

observers = [
    StateValidator(fields=("r", "p", "box"), interval=1),
    TableLogger(
        "outputs/log.txt",
        {
            "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
            "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
                sim.state, sim.conditions
            ),
        },
        interval=100,
    ),
    TrajectoryWriter("outputs/trajectory.xyz", interval=1000),
]
```

## Units

PyDyn keeps one internal convention and converts at boundaries.

| Quantity | Internal Unit |
| --- | --- |
| length | Angstrom |
| time | ps |
| energy | eV |
| mass | amu |
| momentum | `amu * Angstrom / ps` |
| force | `eV / Angstrom` |
| virial | eV |
| pressure/stress | `eV / Angstrom^3` |
| temperature | K |

Use `TargetStress(..., unit="GPa")` or `TargetStress(..., unit="bar")` at the
input boundary when convenient.

## Troubleshooting

- `ImportError` for the CUDA neighbor extension: run
  `python setup.py build_ext --inplace`.
- CuPy cannot find CUDA: install exactly one CuPy package matching the local
  CUDA runtime, for example `cupy-cuda12x` for CUDA 12.x. PyDyn expects CuPy
  arrays during runtime and does not fall back to NumPy.
- NPT rejects a component: the corresponding axis must be periodic. For a 2D
  slab with nonperiodic `z`, only use in-plane components such as `x`, `y`, and
  optionally `xy`.
- Reusing a `State` with a different thermostat or barostat configuration can
  raise a `ValueError`. Remove or recreate the relevant state extension before
  starting a physically different run.


## Uhlenbeck--Ford reference potential

`UFMForceModel` supplies energy, atomic forces and virial for the pair potential
`U(r) = -epsilon * log(1 - exp(-(r/sigma)**2))` inside its cutoff.
It uses eV and Angstrom. Each unordered atomic-number pair needs explicit
parameters; no mixing rule is inferred. Parameters are immutable and positive.

```python
from pydyn import UFMForceModel, UFMParameter, ForceEvaluator
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {
    (1, 1): UFMParameter(epsilon=1.0, sigma=1.4, cutoff=5.6, shifted=True),
})
SharedNeighborList.bind({"reference": ufm}, skin=0.5)
evaluator = ForceEvaluator.from_model(ufm)
```

Alternatively pass a half neighbor list covering every pair cutoff to the
constructor. `UFMParameter.scaled(p=..., temperature=..., sigma=...)` sets
`epsilon = p*kB*temperature` once at construction and defaults to `cutoff=4*sigma`.
The parameter temperature does not follow a thermostat ramp.
The default `shifted=False` uses the unshifted cutoff. `shifted=True` subtracts
`U(cutoff)` so energy approaches zero at the cutoff; the interior force and
virial are unchanged, and the force itself is not smoothed at the cutoff.
The potential diverges logarithmically at zero distance; overlaps are rejected.


## Linear combinations of physical force models

`LinearCombinationForceModel` adds any nonempty number of named physical
providers. The same finite signed coefficients scale energy, forces and virial;
coefficients need not sum to one. Omitted weights default to one. The available
properties are those shared by every declared component. Unknown capability
declarations keep runtime result validation.

```python
from pydyn import LinearCombinationForceModel, ForceEvaluator

mixed = LinearCombinationForceModel({"base": base, "delta": delta})
evaluator = ForceEvaluator.from_model(mixed)
# Between completed steps, change the correction strength:
mixed.set_weights({"base": 1.0, "delta": 0.5})
```

A delta model must predict the residual relative to the baseline. For a TI
coupling window, supply `{"reference": 1-lam, "target": lam}`. Component names
and providers are fixed; `weights` is read-only and `set_weights()` atomically
validates and replaces the full coefficient mapping. It clears the combined
packet, component snapshots and child results. Independent neighbor resources
stay with their providers. Existing
optimized Verlet parameter checks refresh their saved forces automatically.
Update coefficients between completed integration steps; changing a time-dependent
Hamiltonian does work and does not itself constitute equilibrium TI.

Force-only calls compute forces only by default. Set
`retain_component_energy=True` when an observer also needs unscaled component
energies from that force evaluation. Every component, including a zero-weight
one, is evaluated for requested properties. Read unscaled results through
`mixed.component_result(name, property)`; totals and component arrays have owned
storage. Copy arrays before retaining historical values, and treat exposed
results as read-only. Bind shared neighbors explicitly to component models.
The model combines coordinate-independent external coefficients. Coordinate-
dependent weights require extra gradient terms and are outside this interface.
