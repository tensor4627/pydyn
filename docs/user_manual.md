# PyDyn User Manual

PyDyn requires Python 3.10 or later and a compatible CuPy/CUDA runtime.

## Readable Python frontend and notebooks

Start with the [frontend reference (Chinese)](python_frontend_zh.md) and [executable notebook](../examples/notebooks/md_frontend.ipynb). The default Cu/EMT example needs a CUDA CuPy environment. Its optional NEP/sampling profile uses standalone pyGAS and the original model artifacts.

Register a plain function with `sim.attach(callback, interval=100)`. It receives `callback(sim)` after completed steps 100, 200, etc., after updaters and sampling commit, in registration order. There is no implicit step-zero call. Intervals span multiple `run()` calls. Register before `prepare()`, or prepare again after changing registrations, intervals or callback identities. Existing observer objects remain supported. A known explicit schedule lets resident execution batch until the next callback; opaque legacy observers remain per-step boundaries. Retain `.copy()`/`State.copy()` for array history and notify caches after external numerical edits.


## Explicit preparation (experimental)

Python assembly remains unchanged. After constructing a `Simulation`, call `report = sim.prepare()` before `sim.run(nsteps)` to prepare instance-local operator dispatch and supported normal-only MTTK NPT momentum/position fusion. Existing simulations remain on the generic path unless preparation is requested. `sim.prepare(optimize=False)` clears the plan.

The optional native NPT prototype moves the normal-only momentum/position, cell and second-momentum affine fragments, plus built-in thermostat/barostat chain substep loops, into C++/CUDA executors. Build it with `PYDYN_BUILD_NATIVE_NPT=1 CUDA_ARCHES=80 python -m pip install .` (choose `CUDA_ARCHES` for your GPU/toolkit), then call `sim.prepare()` as before. The report identifies native selection; without the extension, preparation retains CuPy fusion. Generic `run()` remains unchanged. Native chain dispatch has shown a small complete-step gain in paired short tests; gains depend on workload and device, and this prototype remains experimental. This is not a complete native NPT loop: force evaluation, neighbors, sampling and callbacks retain their existing execution. Atomic kinetic energy still uses the original CuPy sum on every substep; custom chain implementations retain Python dispatch. Installed extensions that fail to load raise their build/import error instead of silently falling back.

Preparation initializes an uninitialized simulation using its normal initializers and initialization callbacks. Beyond that initialization it does not advance time, change physical state or commit bias history. Kernel warmup uses unrelated temporary arrays. The returned dictionary contains `prepare_seconds`, `optimized` and `fallbacks`; fallback entries describe unsupported fragments, not failed physics checks. Preparation cost may outweigh savings for short runs. Supported plans also report `Generated fixed operator call sequence`; this removes per-node interpretation and empty request scopes while preserving checked Python callback boundaries. Large plans retain interpreted dispatch.

Prepared execution freezes operator order, time coefficients, timestep, provider routing, callback identities, specialization configuration and state array layouts. After changing these, call `prepare()` again; stale plans raise before continuing. Coordinates, momenta, cell, forces and supported thermodynamic target values remain runtime inputs, including exact validation of in-place geometry changes. Public `run()` validates structure at entry; standalone `step()` validates each call; opaque callback boundaries are checked again. Prefer `run(nsteps)` when measuring prepared throughput.

Custom operators, ensemble overrides, shear barostats and unsupported arrays keep generic execution where needed. The first fused fragment requires built-in NEP/EMT providers. Explicit Python boundaries preserve force checks and sampling commit order. Restore a checkpoint into a fresh simulation before calling `prepare()` again.

PyDyn requires Python 3.10 or later and a compatible CuPy/CUDA runtime.

English | [中文](user_manual_zh.md)

An optional [accelerated HotPP NVE example](../examples/hotpp_optimized_nve.py)
is available for geometry-only runs without constraints or hooks. Use the
standard ensembles for NVT/NPT, and include virial in HotPP runtime properties
when pressure is required.

PyDyn is a CuPy/CUDA dynamics, Monte Carlo, and minimization framework for atomic,
cell, and spin degrees of freedom. It is currently a research-code style
project: examples are the best starting point, and the public API is still
being tightened.

## Explicit accelerated dynamics

After constructing a `Simulation`, call `sim.prepare()` to enable instance-local operator dispatch and supported NPT/thermostat CUDA fragments. `sim.prepare(backend="device")` requests the experimental resident operator loop; the returned report distinguishes complete `resident` execution, `hybrid` execution with checked Python boundaries, and `fallback`. The default `auto` backend retains the prepared Python/CuPy path. `sim.prepare(optimize=False)` clears a plan. Preparation uses independent warmup arrays and does not advance an initialized trajectory.

The device route requires the optional native extension, a compatible CUDA/Torch build, supported built-in operators and providers, and FP64 device storage. Plain NEP runs do not load the sampling package. Unsupported custom operations keep explicit checked Python execution. Check the report and compare full steps against the ordinary path before interpreting speed measurements; native graph submissions are not kernel counts. Plans and graph pointers are not checkpoints, so prepare again after restoring a simulation.

Operators may own different force evaluators without an ensemble-level evaluator. Hybrid device execution preserves these routes. Full resident execution currently requires one distinct operator evaluator; zero or multiple evaluators produce an explicit resident fallback reason, while a supported hybrid/Python route can still run.

Use `sim.attach(callback, interval=100)` for a callback after completed steps 100, 200, and so on. Registration and ordering are shared by ordinary, prepared and resident execution; there is no automatic step-zero call. Register callbacks before preparation or prepare again after changing them. Explicit supported schedules permit native batching up to the next callback.

The immutable `pydyn.dynamics.compiler` pointwise API can compose supported FP64 state expressions. The [model-free example](../examples/dynamics/operator-compiler/run.py) shows generated regions and compares them with independent kernels. Force requests, geometry publication, reductions and unknown callbacks remain boundaries. Generated coverage alone does not establish complete-step speedup.

## Save and resume a complete run

For a supported MD, Monte Carlo or FIRE driver, save a single NPZ after a
successful step, sweep or iteration. Set a periodic interval in completed global
steps or save explicitly. Use a fresh driver with the same timestep, atom order,
physical model contents, force routes, weights and scientific configuration.

```python
sim.checkpoint_every(1000, "latest.npz")
sim.run(2500)
sim.save_checkpoint("latest.npz")
# In another process, reconstruct the same driver before calling any run/prepare.
fresh.restore_checkpoint("latest.npz")
fresh.run(5000 - fresh.step_count)
```

Restore skips startup initializers. Re-register periodic saves and prepare
device execution again after restoring. Built-in file writers reserve a new
segment. Give external pyGAS a fresh log directory and use a version providing
`PyGASForceModel.checkpoint_identity` and `checkpoint_config`. This preserves
the committed force packet and history. The separate `pygas.pydyn` checkpoint
format still uses its own loader. For a fixed-cell NEP batch, save each driver
to its own file at the same boundary and restore every member before advancing.
Use a new driver after a partial restore failure. To read only an atomic frame,
use `pydyn.checkpoint.read_checkpoint_frame(path)` with NumPy. Its positions are
in Å, momenta in amu·Å/ps, and velocities in Å/ps when available.

## Accelerated HotPP quick start

Use Linux x86-64, a compatible NVIDIA driver, CUDA Toolkit with nvcc, GCC
with g++, curl and flock. Load the desired modules first. The installer
prefers nvcc on PATH, then CUDA_HOME. It uses CPython 3.10–3.12 with venv,
ensurepip and headers, or fetches Python 3.10 if needed. Set `PYTHON` to
select an interpreter. Without a system Python, specify the target GPU.
On a connected GPU node run `bash install.sh` and source the path printed
after `Ready`.

| Target | Toolkit | Resident checks |
|---|---|---|
| P100, V100 | Prefer 12.6 | Experimental Native CUDA with cu126 |
| 2080 Ti, T4 | 12.6, 12.8, 12.9 | Experimental Native CUDA |
| A100, A800, 3090, 4090, H100, H200 | 12.6, 12.8, 12.9 | Flash and Native CUDA |
| B100, B200, 5090 | 12.8, 12.9 | Flash and Native CUDA |

For P100 and V100 with nvcc 12.8 or 12.9, the installer selects the cu126
Torch wheel. This mixed-minor combination requires on-device validation.
For pre-Ampere runs use `--resident --backend native_cuda --no-compile`
without compensation. Installation checks do not override your run script.

```bash
# Login node with internet access, no GPU needed
bash install.sh --plan --gpu H100 --cuda 12.9
bash install.sh --prepare --gpu H100 --cuda 12.9
# Allocated GPU node after loading CUDA 12.9 and GCC
bash install.sh --offline
source workspace/hotpp-envs/cuda129-cu129-sm90/activate-pydyn
```

Replace H100 with the target name or SM (e.g. sm_90). Share the checkout,
Python installation and environment under identical paths. The environment
contains the HotPP source snapshot. Use `HOTPP_SOURCE` only for trusted local
source during preparation or online installation. The default archive is
checksum verified. Use `PYDYN_ENV_ROOT` for a shared environment directory or
`PYDYN_ENV` for a specific new environment. Existing legacy .venv directories
are left untouched. Choose one architecture per allocation and respect the
scheduler's CUDA_VISIBLE_DEVICES. Reuse the same modules for later jobs.

Checks run on the first visible GPU and compare resident NPT graph replays
with an independent FP64 energy, force and virial calculation using temporary
GaN test weights. Expect one PASS per selected backend and Ready. Validate
production weights separately. Rerun installation after source changes.

The [H–He NPT example](../examples/dynamics/npt-hotpp-hhe/README.md)
requires resident Flash, accepts temperature in K and pressure in GPa,
and can pause at the end of equilibration for inspection. Use `--resume`
with the same run directory to continue from its complete checkpoint.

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

To require native execution, add `--resident --backend flash` (also available
with `fused` or `fast`). Resident NVE uses standard Velocity Verlet.
With HotPP Flash, the two independent options `--inline-radial` and
`--compensated` enable radial interpolation and compensated matrix products.
Both default to off. Check the result against your own weights before using
either approximation. The equivalent Python configuration is

```python
provider = OptimizedMiaoForceModel(
    None, model_file="model.eager.pt", backend="flash",
    radial_table="inline", compensated=True,
)
```

HotPP Native CUDA is optional. The default remains `fast`. With PyDyn's
staged inputs, `backend="auto"` selects Flash without probing the native
library. Only explicit `native_cuda` requests load that backend. Flash
resident execution still needs PyDyn's own compiled device extensions.

Select `--backend native_cuda` to evaluate the Bessel MLP directly in CUDA
with a compatible HotPP build. The equivalent provider settings are
`backend="native_cuda", radial_table=False, compensated=False`. To opt in to
radial interpolation, add `--inline-radial` or pass `radial_table="inline"`.
The native backend rejects `radial_table=True` and `fuse_radial=True`.
Add `--resident` to require the native integration loop.
The native backend needs a CUDA toolkit with nvcc and a supported frozen
short-range MiaoNet. Compensation defaults to off for all providers.
For a resident native_cuda run without a bias, `native_bridge=True` selects
grouped validation and input/output copies when the extension supports them.
Inspect `hotpp_native_bridge` and `hotpp_native_bridge_reason` in the prepare
report. Pass `native_bridge=False` to use the original replay interface.
Where available, this bridge also reuses validated cell metadata when all
nine cell values are unchanged. Inspect `hotpp_cell_cache` and
`hotpp_cell_cache_reason` or pass `native_cell_cache=False` to disable only
this optimization. Atomic positions and physical edges are checked on each
geometry update.
Keep the same backend spelling, interpolation and precision on restore.
Use `--checkpoint-every 1000` and resume with
`--resume previous/latest.npz --outdir new-run` and matching model options.
The resumed step count is additional. A fresh output directory avoids overwrites.

Use a short-range, frozen FP32 eager model with staged distributed padding,
a fully periodic FP64 state, and matching native extensions built with
`PYDYN_WITH_TORCH=ON`. Select `model_file=` for file-based identity. In-memory
models need an explicit `checkpoint_identity()` for complete restart. Use
`SharedNeighborList.bind({"physical": provider}, skin=0.5)` before constructing
the evaluator and inspect `sim.prepare(backend="device")`. Only
`execution_type == "resident"` with a HotPP fragment confirms the native loop.
The graph has a fixed directed-edge capacity. Default sizing uses HotPP's
factor and alignment at preparation. Set `resident_edge_capacity=` or
`--edge-capacity` to reserve more space. On overflow restore the last complete
checkpoint with a larger capacity. For a single static pairs_v1 TorchScript
pyGAS bias bind both providers at unit weight, request energy, forces and
virial, and register the same bias as the sole hook. Use a standalone pyGAS
version supporting HotPP replay ABI 1.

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
Other components, including the standalone pyGAS provider, can participate by
implementing the same request/list contract. The service shares neighbor
ownership while each provider keeps its own force calculation.

The service builds one full candidate list at the largest requested cutoff plus
skin. It refreshes geometry once per distinct configuration, filters on GPU for
each cutoff/full-or-half request, and reuses identical views and CSR conversions.
Filtering reuses master distances and compacts each mask once. Rebuild the NEP
library to enable direct candidate CSR consumption: integer periodic images and
rows persist until rebuilding, and NEP applies its original physical cutoffs.
NEP-only queries avoid per-step filtered CSR and Cartesian-offset construction;
other consumers' views are generated on demand. Older libraries still work.
The default Verlet cell policy is now `"lammps"`: box-corner motion reduces the
available skin before checking atom displacement. Both NEP's automatic list and
`SharedNeighborList` use this default. Choose the former affine policy explicitly
with `VerletCudaNeighborList(..., cell_policy="deformation")` or
`SharedNeighborList.bind(components, cell_policy="deformation")`.
The LAMMPS mode retains the affine bound for changing small/multiple-image or
mixed-PBC cells. It adopts a rebuilding rule, not LAMMPS's search code; the CUDA
cell-list search and explicit-image contracts remain PyDyn's implementation.
Verlet safety checks govern rebuilding; "once" does not mean once for the whole
trajectory. Cell deformation, wrapping, PBC, atom count/order and species remain
part of correctness checks. Returned arrays are read-only by contract. Use one
service per trajectory and bind before running; incompatible sampling geometry
or capacity still raises an error rather than silently dropping neighbors.

PyDyn Verlet reads the small box on the host only when it changes, for validation
and deformation bounds; device-resident PBC still needs a host read. Exact GPU
cache comparison and fused neighbor safety checks still detect in-place edits. The NEP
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

## Independent fixed-cell NEP trajectories on one GPU

`NEPBatch` shares one native NEP engine across independent trajectories.
`ParallelSimulation` advances Velocity-Verlet NVE, Nose–Hoover NVT, or
Berendsen NVT ensembles with matching operator layouts and timesteps. Each
trajectory owns its state and context. Atom counts, fixed cells, and
temperature targets may differ between trajectories.

```python
from pydyn.dynamics import ParallelSimulation, Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, NEPBatch

# Supply independent states and contexts on the current GPU.
batch = NEPBatch("nep.txt", states, library="libpydyn_nep.so", skin=0.3)
simulations = [
    Simulation(state, context, 0.001, [],
               VelocityVerlet(ForceEvaluator.from_model(provider)))
    for state, context, provider in zip(states, contexts, batch.models)
]
group = ParallelSimulation(simulations, batch)
group.run(1000)
group.finalize()
```

Use unprepared simulations without embedded updaters. The supported cases have
fixed cells, fixed periodic boundary settings, and fixed atom counts. After a failure
during integration or observer execution, restore fresh simulations at the same
completed step and time and create a new group. If restoration replaces the
states, call `fresh_batch.rebind([sim.state for sim in simulations])` before
that batch evaluates forces.

The [NEP parallel runner](../examples/nep_parallel.py) accepts an explicit
structure, model, native library, timestep, and temperatures. Rebuild the
NEP library with `tools/build_nep_backend.py` to use the versioned batch
candidate route. Older libraries can use the checked Cartesian-offset route.
Run `python -m tools.benchmark_parallel --help` for paired complete-step
timings against independent NVE simulations on the same GPU.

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

`State.from_atoms()` converts atomic momenta from ASE units to amu·Å/ps by
default (`momentum_units="ase"`). If the ASE structure has no momenta, the
imported momenta are zero. Remove any manual ASE-to-PyDyn scaling applied
after import. If an older script already stores PyDyn momentum values in the
ASE object, use `State().from_atoms(atoms, momentum_units="pydyn")` to copy
those values directly.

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

### Interfacial DMI and frozen eager SOC fields

`InterfacialDMIForceModel` accepts oriented half `bonds` and optional integer
`images` (r_ij = r_j - r_i + image @ box). Supply either polar `normals` (3,)
or (M,3), or axial `d_vectors` (M,3) in eV. The defaults are J = 0.001 eV and
D0 = 0.00055 eV, with D_ij = D0 * (normalized_normal x rhat_ij). Each image
bond occurs once; reversing it changes both its image and D sign. Distinct
periodic images are retained. Connectivity is explicit, with no cutoff.
Normal-derived D follows current coordinates/cell; update the supplied normals
when the structure's normal changes. In-place normal/parameter changes invalidate
reference results. For O(3), geometry/normals are polar and spins/D/fields axial.

`EagerSOCMiaoForceModel(neighbors, loaded_model, cutoff=3.0)` accepts an already
loaded eager HOTPP SOC model and makes an independent copy. For a trusted
eager model saved with `torch.save(model, path)`, use
`EagerSOCMiaoForceModel(neighbors, model_file=path, cutoff=3.0)`. Both paths
freeze the owned CUDA FP32 model and keep the input moment differentiable.
Supply the original cutoff if the module has no cutoff metadata, and a full
directed neighbor provider covering it.
The adapter keeps edges strictly inside the model cutoff, including distinct
periodic images within that range.
Every request builds fresh owned inputs and a fresh graph; HOTPP's original
feature definitions remain intact. It requests `magnetic_forces`, the full
raw-moment derivative F_m = -dE/dm. It does not use HOTPP's `spin_torques`
direction derivative. Parameters remain frozen without disabling input gradients.

Both providers expose `MAGNETIC_ENERGY` (eV), `MAGNETIC_FORCES` (eV/mu_B), and
`SPIN_TORQUES = nominal_mu * F_m` (eV); the eager provider also exposes total
`POTENTIAL_ENERGY`. They supply fields for spin dynamics. Coupled atomic MD
requires an atomic force provider routed separately. The existing SIB supplies
its own inverse nominal moment and cross products. An optional boolean
`magnetic_mask` must match nominal moments > 0.01 mu_B. Inactive markers require
exactly zero nominal moment and direction, retain their geometry and stay zero.

At a SIB midpoint the direction array may be nonunit: m = fixed_nominal_mu *
vector. Neither adapter nor `SpinExtension.copy()` renormalizes this state.
The DMI reference extends its stated bilinear Hamiltonian off the sphere;
the eager path differentiates the original HOTPP energy at that raw m. These
continuations need not agree even for models fitting the same static labels.

With the TorchScript `MiaoForceModel(..., spin=True)` interface, `SPIN_TORQUES`
requests the direction derivative. An explicit `MAGNETIC_FORCES` request returns
the full raw-moment derivative, including after direction and geometry requests.
Spin-enabled TorchScript calls run with JIT optimization disabled for this
gradient consistency.

The [bounded example](../examples/spin/dmi-soc-sib/README.md) uses the same
SIB with dt = 0.001 ps, alpha = 0.1, T = 0 K and four steps for either path.
State/integration and results are FP64; the eager model is FP32 without
autocast. B in Tesla is F_m / mu_B_eV_per_T, not the eV-valued SPIN_TORQUES.
`python -m tools.validate_spin_fields --help` describes the external loaded-model
factory and ASE full-label inputs. It reports reference/label parity, original
FP32 model parity, an independent ASE/FP64 comparison, fitting errors and short
SIB finiteness separately. It does not train or run a production trajectory.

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

To replay a fresh stochastic run, set `cp.random.seed(seed)` on the simulation
device before initialization and keep the same software and draw order at startup.
Atomic momentum initialization uses CuPy's global stream. Each SIB operator
draws its first noise sample and a seed from that stream, then draws subsequent
LLG noise from its own generator. A complete checkpoint restores this generator.
The same seed can give different trajectories in versions that used the global
stream for every noise sample.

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
continues. These methods export and load sampler state in memory. To save a
complete supported MC run to disk, use the driver's
[complete checkpoint](#save-and-resume-a-complete-run).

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


## Native pyGAS sampling

PyDyn integrates the trajectory. Standalone pyGAS supplies the bias model,
force provider, full-step sampling state and restart API.

### Install PyDyn and pyGAS

Use the same Python 3.10+ environment for both packages and choose matching
CUDA builds of CuPy and PyTorch. For ordinary sampling with CUDA 12, install
PyDyn with `python -m pip install -e ".[cuda12]"`. Install a standalone pyGAS
wheel or source checkout with `python -m pip install /path/to/pygas`.

For the resident path, build the PyDyn wheel in Linux or WSL using the active
CUDA PyTorch, toolkit, CMake, pybind11, setuptools and wheel. Set `CUDA_ARCHES`
for your GPU. The example uses compute capability 8.9.

```bash
PYDYN_WITH_TORCH=ON CUDA_ARCHES=89 python -m pip wheel --no-build-isolation --no-deps . -w dist
```

Install the resulting wheel in the matching environment with the usual PyDyn
dependencies. It includes both `_native_npt` and `_native_device`. Use a NEP
library with candidate ABI v1 and a pyGAS build with the resident adapter, which
requires `RESIDENT_API_VERSION == 1` in `pydyn.dynamics.resident_api`. Resident NPT
also requires the supported CuPy 13.6.0 FP64/LU configuration. Use the preparation
report below to verify the installed adapter and the selected model together.

### Assemble a sampling simulation

Define CVs and biases with `pygas.base` or construct a graph with
`pygas.build_model`. `pygas.pydyn.PyGASForceModel` accepts a Python
`torch.nn.Module`, `.pt`, `.pt2` or a bundle manifest. It makes a private FP64
copy of Python models and uses in-memory TorchScript by default. Pass
`backend="eager"` to run a Python model directly. Use `pygas.export_model_bundle`
to export deployment artifacts. AOTI requires a compatible manifest and exact
Torch/CUDA/C++ ABI, device and shape compatibility. Loading a selected `.pt2`
raises an error if those checks fail.

```python
from pygas.pydyn import PyGASForceModel
from pygas.runtime import SamplingConfig
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList

config = SamplingConfig(mode="static", atomic_numbers=tuple(map(int, atoms.numbers)),
                        cv_size=1, neighbor_rc=cutoff, max_neighbors=capacity)
bias = PyGASForceModel(cv_bias_model, config,
                      CudaNeighborList(len(atoms), capacity, cutoff), log_dir=log_dir)
models = {"physical": physical_model, "bias": bias}
SharedNeighborList.bind(models, skin=skin)
evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(models))
sim = Simulation(state, context, dt_ps, initializers,
                 VelocityVerlet(evaluator), hooks=[bias])
```

The same `bias` instance supplies force properties and receives trajectory
hooks. For a different supported ensemble, pass the evaluator to its force
operators. Every force consumer must reach all configured bias providers.
Choose the cutoff, skin, CV and output cadence for the actual model and
trajectory. A complete CLI example uses a mean-distance umbrella with a hard
neighbor cutoff. [NEP sampling example](../examples/nep_sampling.py)

The example defaults to `--neighbor-mode shared`. Each consumer validates its
geometry and capacity. Use `--neighbor-mode pydyn` or `gpumd` to compare
independent searches, or set `debug_neighbor_checks=True` to run the strict
pyGAS input checks.

The standard NVE, Nose-Hoover and Berendsen NVT, and MTTK NPT ensembles support
`cvonly`, `static`, `metad`, `wtmetad` and `opes` with compatible artifacts.
MetaD and WTMetaD require `deposit_interval`. The OPES model owns its pace and
parameters. Use full PBC, CUDA FP64 geometry and right-handed cells with heights
strictly greater than twice the bias cutoff. Only momentum-only COM constraints
are supported. The legacy `CudaNeighborList` searches in FP32. Shared PyDyn
Verlet geometry uses FP64, and native NEP uses its own mixed precision.

### Experimental static TorchScript resident execution

Use one built-in `NEPForceModel` with `neighbor_backend="pydyn"` and one
`PyGASForceModel`, both at weight `1.0` and bound to the same checked neighbor
service. Register the bias as the sole hook. Select `mode="static"`, the dynamic
`pairs_v1` ABI and TorchScript. You can pass a Python model for in-memory
scripting, a saved `.pt`, or a bundle that selects TorchScript. Keep the default
`retain_component_energy=False` and `debug_neighbor_checks=False`.

```python
report = sim.prepare(backend="device")
print(report["execution_type"], report["native_fragments"])
print(report["python_boundaries"], report["fallbacks"])
sim.run(steps)
```

| Request and configuration | Report | Execution |
| --- | --- | --- |
| `device` with the supported static TorchScript and NEP composition | `resident` | The native loop evaluates the original scripted model and its derivatives. Scheduled logs and callbacks run in Python at completed-step boundaries. |
| `device` with that composition and an opaque observer | `hybrid` | The force loop stays native and returns to Python every step to run the observer. |
| `device` with unsupported resident inputs and supported native numerical nodes | `hybrid` | Uses checked Python force and lifecycle boundaries. This includes eligible hybrid runs with eager, compatible AOTI, history-dependent bias, masked pairs or nonunit weights. |
| `device` without compatible native coverage | `fallback` | Uses the available Python/CuPy path and reports why the native route was unavailable. |
| `auto` | `fallback` with `backend="auto"` | Uses the normal checked force provider and hook with available local operator preparation. |

To run without a plan, call `sim.run(steps)` directly. For a device plan,
inspect `native_fragments` for the TorchScript path and `python_boundaries`
for the handoffs. A `sim.attach(callback, interval=...)` schedule lets the
loop run until the next due event. Measure complete steps for your model and
configuration.

Resident state arrays are live views. Use `.copy()` or `State.copy()` for history.
Replacements with the same layout are imported at a public boundary. Prepare
again after changes to layout, species, PBC, operator structure or the frozen
model configuration. Keep numeric edits on the simulation's current stream.

### Logs, callbacks and full-step restarts

The bias packet is committed before observation. When a sampling log and
callbacks are due at the same step, pyGAS writes the log first, then the
callbacks run in registration order. When a resident callback returns after
editing geometry, PyDyn refreshes the packet for the next observer and future
checkpoint reads. The sampling step, revision and written log row are preserved.
For geometry edits between runs, `sim.prepare(optimize=False)` publishes the
refreshed packet before detaching resident storage.

Import `save_checkpoint` and `load_checkpoint` from `pygas.pydyn`. Call
`save_checkpoint(sim, "checkpoint.pt", physical_id=...)` after a complete step.
This single file stores MD state, thermostat/barostat state, committed histories
and the force packet for restart. Use a stable identity for the potential and
parameters, such as a SHA256 of the model file. Start from a fresh simulation
with matching model identity and force composition, `initializer=[]` and a
fresh log directory. Call `load_checkpoint(fresh_sim, "checkpoint.pt",
physical_id=...)` before initialization. Then run the ordinary path or call
`fresh_sim.prepare(backend="device")` to rebuild the resident plan. A failed
integration segment locks the trajectory until fresh restoration.

`GASCVlog.txt` holds the bias, CV and mean bias-force columns, and
`GASCVsteps.txt` maps them to completed steps. With logging enabled, a fresh
static run writes step 0. A resumed run begins with the next due log step.

Use `pygas gui` to build and export models. The pyGAS CLI also provides
`reweight`, `opes-reweight` and `opes-flooding`.
Use explicit workspace/output paths, keeping runs under ignored `workspace/<task>/`.
Use the local `pydyn-sampling` skill for MD execution and the standalone
pyGAS skills for model, export and analysis workflows.

### Migrating sampling scripts

| Existing import or call | Current entry point |
| --- | --- |
| `pydyn.bias.base.*` or `pydyn.sampling.base.*` | `pygas.base.*` |
| `pydyn.bias.PyGASForceModel` | `pygas.pydyn.PyGASForceModel` |
| `pydyn.bias.masked.MaskedMeanDistanceUmbrella` | `pygas.base.bias.MaskedMeanDistanceUmbrella` |
| `pydyn.bias.SamplingConfig` or `BiasRuntime` | `pygas.runtime.SamplingConfig` or `BiasRuntime` |
| `BiasedForceEvaluator(base, bias)` | `ForceEvaluator.from_model(LinearCombinationForceModel({...}))` |
| `save_checkpoint(sim, bias, path, physical_id=...)` | `pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` |
| `PairedCheckpointWriter` | Register a periodic `sim.attach(...)` callback that calls `pygas.pydyn.save_checkpoint` |
| `pydyn-sampling gui` | `pygas gui` |

The legacy CLI commands forward to the standalone pyGAS CLI. To resume a
legacy paired JSON checkpoint, use the PyDyn/pyGAS revision that wrote it.

### Paired sampling-neighbor short benchmark

Run `python -m tools.benchmark_sampling_pairs --help` from the PyDyn checkout in an environment with standalone pyGAS and a CUDA GPU. The tool compares current candidate pairs with the frozen filtered reference in independent processes. Supply your structure, NEP library/potential, saved CV artifact and a JSON object of `SamplingConfig` fields. Atom order is taken from the structure and checked against `atomic_numbers` when provided. The `--gan-repeat 3 --umbrella 2.0 0.2` engineering fixture takes the place of `--structure` and `--cv-model` and requires a Ga/N potential, static mode and one CV.

Use `--comparison geometry` to compare the fused sampling lifecycle guard with its frozen `512adb8` implementation; both paths use candidate pairs. The default `--comparison pairs` continues to compare filtered versus candidate pairs. Each report names its comparison, and the geometry diagnostic measures exact coordinate/cell checks separately from snapshot copying.

```bash
python -m tools.benchmark_sampling_pairs --structure structure.xyz --model nep.txt --library build/nep/libpydyn_nep.so --cv-model bias.pt --sampling-config sampling.json --temperature 300 --dt 0.001 --ensemble npt --t-tau 0.1 --p-tau 1.0 --pressure 0 --skin 0.3 --output benchmarks/pairs-comparison
```

Times and damping constants are in ps, pressure in GPa, temperature in K, and skin/cutoff in angstrom. For a static one-CV model, `sampling.json` can contain `{"mode":"static","cv_size":1,"neighbor_rc":3.0,"max_neighbors":64,"log_interval":100}`; scientific settings must match the actual model. For MetaD/WTMetaD supply `deposit_interval` and enough `history_capacity` for warmup plus measurement; OPES capacities and model parameters must match the artifact. Velocities are generated deterministically from `--seed` and the requested temperature, with COM momentum removed; structure velocities are not used.

Defaults are 20 warmup steps, 200 measured steps and five paired repetitions. The output directory must be new. Sampling file output is disabled unless `--write-logs` is supplied; then the configured log interval applies. Full-step acceptance uses uninstrumented block wall time. Separate diagnostic runs report inclusive/exclusive wall stages, actual candidate-CSR calls, per-step p95 and probe overhead. Diagnostic p95 includes synchronization overhead. Memory fields distinguish sampled device usage, CuPy pools and Torch allocations; they are not an exact per-process total peak. Raw results, identities and background GPU load stay under the ignored output directory. This tool compares PyDyn paths, not standalone GPUMD full-step performance.

Reported `buffer_bytes` counts resident CuPy storage and captured CuPy pools only. Torch graph pools, candidate graphs, NEP and driver allocations are excluded; measure peak memory separately.

For native-loop benchmarks, `tools.benchmark_native_execution` additionally accepts `--stepwise` and `--observer-interval N` to measure public-entry and built-in scalar-history handoff costs in separate runs. Fixed-capacity masking can increase model arithmetic and memory despite reducing submissions; resident execution is not a throughput guarantee.

Existing masked artifacts remain readable through the checked provider path. For an engine comparison, use the identical model file and matching LibTorch builds. Report model execution and MD handoff costs separately.

### Composable pointwise CUDA compilation

`Simulation.prepare()` now lowers supported operators from `ensemble.op_list` into FP64 CUDA regions. The order and time coefficient of each operator remain authoritative; compilation does not require a named ensemble or a fixed splitting sequence. Original base `PositionOp` and supported `MomentumOp` implementations can participate. To describe a custom component-local update once for both standalone and fused execution:

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

damping = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.2 * timestep())),
)), label="Example damping")
# Insert damping into ensemble.op_list with the desired time coefficient.
report = sim.prepare()
for region in report["operator_compilation"]:
    print(region["operator_indices"], region["kind"], region["reason"])
```

This damping expression illustrates composition; it is not an equilibrium thermostat. `field("r")` and `field("p")` denote the current Cartesian component, and `field("m")` its atom's mass. Stores execute in order and can update `r` or `p`. Expressions support arithmetic, `exp`, `expm1`, `sqrt` and explicit `fma`. There are no cross-atom accesses or implicit Python tracing. Programs are immutable; replacing a program or changing the operator structure requires preparing again. Standalone `PointwiseOp` requires nonaliasing contiguous FP64 CuPy arrays on the current device.

Reports include generated CUDA source and a hash for each kernel, along with preserved boundaries. Force requests, geometry notifications, unsupported operators and code-size limits split regions. Reductions, NEP, original pyGAS models and Python callbacks retain their existing execution paths. These pointwise regions use the prepared dispatcher; explicit device preparation can instead lower supported NPT compositions to the native operator program described below. Neither coverage nor kernel count alone establishes complete-step acceleration. `prepare(False)` clears the prepared plan. A runnable independent-versus-fused example is [operator-compiler/run.py](../examples/dynamics/operator-compiler/run.py).

### Native NPT programs compiled from operator lists

With `prepare(backend="device")`, supported normal-only MTTK NPT operators now form an ordered native instruction program from `ensemble.op_list`. All ten standard entries are covered: pressure chains, thermostats, pressure drives, momentum, position and box updates. The compiler preserves each entry's time coefficient and inserts explicit force and geometry boundaries. Momentum and position use separate native instructions; the additional fusion did not establish a complete-step benefit. Chains and pressure drives use captured reductions and their existing numerical kernels; they are not collapsed into one global kernel.

The native loop follows the prepared instruction list rather than fixed operator positions. Splitting a momentum, position or drive update into multiple entries, changing coefficients, and changing the number of thermostat entries can therefore remain native when each entry meets the supported contracts. Reordering still defines the user's integration scheme; the compiler does not certify its physical suitability. Changes after preparation require preparing again. `report["operator_compilation"]` shows original indices, instruction kinds and substep lengths. Force requests are coalesced only across declared operations that preserve the known providers' geometry inputs; actual force reuse still checks exact geometry.

This execution IR supports identified built-in normal NPT primitives, continuous FP64 storage and the checked shared NEP bridge, including [eligible static pyGAS TorchScript models](#experimental-static-torchscript-resident-execution). Unknown operators, overridden methods/configuration, shear and custom hooks use checked paths where available. Checkpoints contain physical and model state. Prepare the execution plan again after restore.

The lowering itself uses operator metadata, but the original pyGAS adapter still validates built-in ensemble types: use a supported built-in NPT container when composing its operator list. A plain `Ensemble` remains rejected at sampling initialization.

### Custom pointwise nodes in resident NPT

Insert an explicit `PointwiseOp` into the built-in NPT `op_list`, then call `prepare(backend="device")`. Supported immutable state-only component expressions become individual native graph instructions, with their own time coefficients and ordered stores. For example, a store of `p * exp(-0.1 * timestep())` to `p` at coefficient 0.3 demonstrates damping; it is not an equilibrium thermostat. The preparation report lists each `pointwise` node's CUDA source, hash and read/write fields.

These nodes cannot call arbitrary Python, providers or cross-atom reductions. Coordinate writes invalidate geometry at the original boundary; momentum-only writes do not add unrelated force requests. A final geometry change must still be followed by an original force request, otherwise the full native route explicitly falls back. No additional physical evaluation is invented for compilation. Programs, metadata and layouts are frozen; numeric edits and same-layout replacements follow the resident boundary contract. Rebuild the optional extension for instruction ABI 4.

### Native ordinary atomic MD

`prepare(backend="device")` also accepts the built-in `VelocityVerlet`, `NVTNoseHoover` and `NVTBerendsen` operator lists, including supported reordered/split entries. These lists use the same native instruction loop as NPT, with shared-neighbor NEP and an optional static `pairs_v1` model supplied by an adapter. NVE/NVT do not require a pressure-chain extension. Constant and linear temperature schedules remain runtime inputs. The default `auto` path uses local prepared dispatch. Rebuild the optional device extension for instruction ABI 4.

The preparation report distinguishes complete resident execution from paths with Python boundaries. Ordinary MD retains exact geometry checks, independent physical/bias forces, callback order and cross-mode sampling checkpoints. A same-layout array replacement at a public boundary is imported into owned storage; replacing a State extension requires preparing again.

### Optional resident provider registration

An optional force-provider package can register its own adapter through `pydyn.dynamics.resident_api.register_resident_provider`. Load the package's adapter before calling `prepare(backend="device")`, and construct the evaluator and hooks as directed by the package. PyDyn selects an adapter for the exact registered provider class and a matching instance configuration. `RESIDENT_API_VERSION = 1` supports one shared-neighbor NEP route with an optional static `pairs_v1` TorchScript model. See the [adapter contract](developer_manual.md#optional-execution-adapters) for implementation details.

Check `execution_type` and `fallbacks` in the preparation report. A public adapter that cannot enter the resident loop uses checked Python force calls and lifecycle hooks, with `hybrid` numerical execution where supported. The embedded adapter sends rejected layouts to its legacy prepared path.

### Spin operator plans

`TSPINNVE`, `TSPINNVT`, `SpinLLG`, `SpinNVTNoseHoover` and normal-only `SpinMTTKNPT` can use `prepare(backend="device")` with native numerical nodes and explicit Python provider/RNG boundaries. The report says `hybrid`, identifies each operator and lists boundary reasons; the normal driver still performs completed-step callbacks in their original order. This mode does not extend pyGAS to spin sampling.

Freeze the active spin mask/DOF while a plan is installed. Numeric spins, momenta and valid inertias may change at public boundaries; layout, operator/configuration or extension-object changes require preparation again. SIB preserves its two magnetic requests, one shared noise draw and independent predictor. Prepare the plan again after restoring a [complete checkpoint](#save-and-resume-a-complete-run). Treat this as explicit experimental execution: native node coverage alone does not establish faster full steps.

Spin timing fixtures are explicit: `benchmark_layered_spin --fixture bulk32` uses the 32-site validation system; `--fixture pair` uses a two-site system to bound the reference Heisenberg provider’s expensive axis-unique comparisons. Each paired run uses the same fixture and parameters. Neither tiny-fixture result establishes large-system throughput. The canonical-spin cross-mode plan comparison uses independently owned `State.copy()` snapshots.

### Custom operator registration and local Python boundaries

`pydyn.dynamics.compiler.register_pointwise(MyOperator, program)` registers an exact class with a static state-only `PointwiseProgram`. Declare `planning_mode="read_then_write"`, matching `modifies`, and empty property/extension requests. The registrant guarantees equivalence to `apply()` for every instance. Mutable instance parameter lowering is not supported; construct individual `PointwiseOp` programs instead. Subclasses do not inherit registration. Overridden implementations/effects fall back, and re-registration invalidates prepared plans. No user CUDA/Python source strings are compiled.

An unknown operator in a device hybrid plan becomes a local Python node while supported neighbors remain native. The node blocks property lookahead, fully invalidates provider results before and after invocation, retains time coefficients and geometry notifications, and imports supported array replacements before resuming. Partial failures lock the trajectory even if the plan is subsequently cleared. Custom whole-step methods and lists with no native nodes retain their original route. Measure complete steps to assess performance.

Use `format_execution_plan(sim.prepare(backend="device"))` to inspect native/Python nodes, reasons, provider routes, half-open instruction ranges and graph submission counts. Graph counts are not CUDA kernel counts or timings. Continuous NEP and hybrid execution share the pointwise registry; complex reduction/spin adapters remain built-in. Previously rejected cross-node fusion is not restored.

```python
from pydyn.dynamics.ensembles.base import Operator
from pydyn.dynamics.compiler import (
    PointwiseProgram, Store, field, register_pointwise, format_execution_plan,
)

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    modifies = ("p",)

    def apply(self, state, context, dt):
        state.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
# Insert explicitly at the desired position in your simulation's op_list.
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
print(format_execution_plan(sim.prepare(backend="device")))
```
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


### Bias as an ordinary force component

Install the standalone package to use `pygas.pydyn.PyGASForceModel` as an
ordinary force component and a PyDyn lifecycle hook.

Compose any nonempty number of distinct providers with
`LinearCombinationForceModel`. Weights are finite signed numbers and default
to one; they need not sum to one. For example:

```python
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel

combined = LinearCombinationForceModel(
    {"physical": physical_model, "correction": delta_model, "bias": bias},
    {"physical": 1.0, "correction": 1.0, "bias": 1.0},
)
evaluator = ForceEvaluator.from_model(combined)
sim = Simulation(state, context, dt_ps, [], VelocityVerlet(evaluator), hooks=[bias])
```

Register each bias instance exactly once in `hooks`. Multiple independent bias
providers keep separate histories and commit once per completed MD step. All
force-consuming operators must route through every registered bias; operators
may retain their own evaluator. Querying or invalidating E/F/virial does not
evaluate or deposit again. Coefficients scale the resulting packet; each bias
algorithm retains its own unscaled parameters and history. Update coefficients
between complete steps with `set_weights()` and prepare again if execution was
prepared. These general sampling compositions use checked Python force requests
and lifecycle commits. See the [static resident requirements](#experimental-static-torchscript-resident-execution)
for the optional unit-weight NEP and TorchScript pairing.

### Optional component checkpoint state

Components may implement `state_dict(state, conditions)` and
`load_state_dict(payload, state, conditions)`. The common collector covers the
ensemble, actual operators, registered state extensions, hooks and updaters;
shared objects are collected once. NHC/MTTK extensions retain all chain arrays,
dummy endpoints and reference-target metadata. Bias providers retain committed
histories and the saved pre-deposition force packet.

`CheckpointWriter("latest.xyz", components=True)` publishes an immutable,
checksum-verified frame/component generation and a
`latest.xyz.components.json` manifest. State uses NumPy arrays and typed JSON
without pickle. The atomic frame alone is still not an exact MD restart.
`read_component_checkpoint(manifest)` reads the companion, and
`restore_component_state(sim, saved)` loads configured components after the
matching core state and clock have been restored. It checks component classes,
slot aliases and clock before any load; a partial component-load failure locks
the trajectory. No classes or prepared plans are created from a checkpoint.

For supported biased MD, use `pygas.pydyn.save_checkpoint` and `load_checkpoint`
with fresh configured objects, `initializer=[]`, and the physical-potential
identity. The full-step file includes the component state and checks composition
routing, weights and the identities of the configured bias providers.

## Absolute free energy by thermodynamic integration

Thermodynamic integration (TI) connects the system of interest to one whose free
energy is known and integrates the derivative of the Hamiltonian along the
artificial path between them:

```
dF = integral_0^1 <dH/dlambda>_lambda dlambda
```

The average is taken **at fixed lambda**, so each lambda is an independent
simulation with its own equilibrium trajectory. PyDyn provides two building
blocks and deliberately nothing more:

* `UFMForceModel`, the Uhlenbeck--Ford reference potential, whose divergence at
  zero separation is logarithmic and whose reference path starts at an ideal gas;
* `LinearCombinationForceModel`, which adds physical potentials with configurable
  weights and exposes each component's **unscaled** energy.

### The two paths

| path | Hamiltonian | integrand | from → to |
|---|---|---|---|
| `reference` | `K + lambda U_ref` | `U_ref` | ideal gas → reference fluid |
| `coupling` | `K + (1-lambda) U_ref + lambda U_target` | `U_target - U_ref` | reference fluid → target |

Each path runs `lambda = 0` on a system whose free energy is known and
`lambda = 1` on the next one, so the contributions add:

```
F_target = F_ideal + dF_reference + dF_coupling
```

Build one model and one trajectory per lambda value:

```python
from pydyn import UFMParameter, UFMForceModel, LinearCombinationForceModel
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {(1, 1): UFMParameter.scaled(
    p=100, temperature=2000, sigma=1.4, cutoff=5.6, shifted=True)})
SharedNeighborList.bind({"target": target, "reference": ufm}, skin=1.0)
mixed = LinearCombinationForceModel(
    {"target": target, "reference": ufm},
    {"target": lam, "reference": 1.0 - lam},     # coupling path
    retain_component_energy=True,
)
```

### What the API does and does not give you

`mixed.results` holds the independently owned scaled totals that drive the
dynamics. The integrand is **not** that; it is the difference of the unscaled
components:

```python
u_target = mixed.component_result("target", "potential_energy")
u_ref = mixed.component_result("reference", "potential_energy")
dH_dlambda = u_target - u_ref
```

Dividing the weighted total back apart would lose all significance near the
endpoints, where one weight approaches zero. Components are therefore evaluated
even at zero weight. All requested component results are owned snapshots
published and invalidated together with the mixed packet. Copy them before
retaining them across later evaluations.

Pair parameters use eV and Angstrom and are explicit for every unordered
atomic-number pair; no implicit mixing rule is applied. The default UFM cutoff
is unshifted, matching LAMMPS `pair_style ufm` without `pair_modify shift yes`.
Set `shifted=True` to subtract the energy at the cutoff, matching LAMMPS with
`pair_modify shift yes`; the TI example uses this continuous-energy option.

Each window writes the direction it actually ran, so an integrator can derive
each path's sign from the metadata (`known_end`) instead of hard-coding it. A
sign that lives outside both integrals cannot be caught by any quadrature,
endpoint or cross-implementation check; recording it per window is what makes it
checkable rather than remembered. Record the mass and the prescribed temperature
alongside the samples for the same reason -- the ideal-gas term depends on both,
and neither can be recovered from the trajectory afterwards.

The result is a **classical fixed-(N, V, T) Helmholtz free energy of the target
model, per atom, in the Stirling convention, relative to that model's energy
zero.** It is not exact at finite `N` (the exact canonical correction is
`ln(N!)/N - ln(N) + 1`), not a Gibbs free energy, and not a quantum-nuclear one.
A single-mass ideal-gas term also describes a one-component system only.

Equilibrium TI holds **lambda fixed within each window**. Parallelize independent
windows across processes and treat
the choice of lambda grid, sampling length and reference parameters as scientific
decisions that this API does not make for you. In particular, quadrature
convergence is not implied by a small statistical error: comparing a trapezoid in
`lambda` against one over an `s = sqrt(lambda)` grid is a diagnostic, not an
error bound or convergence test. Compare a finer grid and test block lengths.

The complete workflow — a window runner and an integrator, with the consistency
checks and the two-quadrature diagnostic — is in
`examples/dynamics/ti-hotpp-ufm-window`; both are example scripts rather than
library APIs, because the statistics and quadrature conventions above are not
universal. The example integrator requires at least two production samples
and two nonempty blocks per window and rejects nonfinite statistics. These
are minimum validity checks; assess independence and block-length sensitivity
with longer trajectories.
