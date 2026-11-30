# PyDyn Developer Manual

English | [中文](developer_manual_zh.md)

This manual describes the architecture and extension conventions for PyDyn.
It is written for contributors adding force models, ensembles, state
extensions, minimizers, observers, or examples.

## Prepared and resident execution contracts

`pydyn.dynamics._execution` freezes operator structure and routing in an instance-local plan. Public run/direct-step entry and opaque callbacks revalidate structure; numeric arrays and thermodynamic targets remain live. Generated call sequences bind only internal numeric names and retain request scopes, operation order, geometry notifications and exception unwinding. Native pointwise lowering accepts immutable supported programs, never arbitrary user source text. Unknown operators become explicit Python boundaries with provider invalidation and checked cursor acknowledgment; failed partial steps lock the trajectory.

The optional resident backend owns device state buffers, performs independent warmup, and captures only supported built-in graph nodes. Plain providers must remain eligible without importing `pydyn.sampling` or Torch merely for eligibility checks. The shared NEP candidate adapter requires full 3D periodicity and versioned ABI; unsupported providers retain checked Python requests. Native reports distinguish actual executed regions, hybrid boundaries and fallback, and graph submissions must not be described as CUDA kernel counts. Checkpoint restoration creates a new plan rather than restoring graph pointers. Verify ordinary and native complete steps, continuation and provider cache behavior separately.

For `_native_npt`, build with `PYDYN_BUILD_NATIVE_NPT=1` and a GPU-specific `CUDA_ARCHES`. `_native_device` is an additional optional CMake build with `PYDYN_WITH_TORCH=ON`; use the active Python/Torch toolchain and a fresh build directory after source changes. Binaries and benchmark results stay untracked. Default installation does not require the sampling package.

## Native NEP backend

### Disconnected NEP batches

`NEPBatch` combines fixed-cell replicas in one native workspace and publishes
owned per-replica energy, force and virial packets. Each replica supplies its
own validated neighbor geometry. The candidate ABI v1 binds each CSR row to its
replica's cell. Each edge stays inside its source replica, including distinct
periodic images. Candidate capacity and geometry are verified before dispatch.
Older libraries and overridden neighbor providers use checked offset graphs.

`ParallelSimulation` runs the existing built-in NVE/NVT operators in lockstep.
A force request triggers the shared batch. Force request scopes, geometry
notifications, constraints and observer order follow the ordinary driver.
Replica state, neighbor services and extension buffers remain independent. Any
partial execution failure locks the whole group for fresh restoration.

`tests/test_parallel.py` compares real GPU packets with independent NEP and
checks trajectories, result ownership, fallback and failure handling. Set
`PYDYN_NEP_MODEL` and `PYDYN_NEP_LIBRARY` to exercise those cases. The paired
`tools.benchmark_parallel` reports aggregate throughput from complete MD steps.

### Single-trajectory NEP

`pydyn/forces/native/nep_bridge.cu` owns GPUMD `NEP` and device buffers. The
internal-search adapter packs/wraps AoS coordinates into GPUMD's SoA layout on the GPU;
CuPy views keep their engine owner alive across adapter resize/deletion.
Virial planes `xx yy zz xy xz yz yx zx zy` map to the full Cartesian tensor.
Ordinary calls cache the complete E/F/virial packet using exact snapshots of
N, coordinates, cell, species and PBC, with no context dependencies. Momentum
and bias-history changes do not invalidate the physical potential. Coordinate,
cell and species edits (including in-place edits) must miss the cache.
Fixed-cell fresh calls reuse metadata.
`invalidate_results()` clears that binding as well as results, preserving native
allocations. Independently checked metadata snapshots survive result invalidation:
species are downloaded and vectorized into types only when changed. New libraries
export `pydyn_nep_configure_cell` to update the small host cell/PBC without uploading
types. Older libraries reuse the host type map but still upload types on cell changes.
Rebuild the library to enable the cell-only path. Engine replacement resets metadata.
New builds additionally export `pydyn_nep_configure_device_cell`: the cell argument
is a device pointer; PBC and optional types are host pointers. GPU-owned `Box` and
`ExpandedBox` buffers outlive all kernels. `tools/nep_device_patch.py` adapts kernel
arguments to read these buffers without changing descriptor/force formulas; checked
source anchors reject unknown layouts. GPU inversion and expansion preserve the
upstream FP64/FP32 division of precision, but rounding need not be bitwise identical.
Only five integers are downloaded at configuration: validity, small/large route and
three bin counts. Host allocation/dispatch and native neighbor-rebuild checks still
synchronize. Cell updates force neighbor rebuilding on both device and host paths.
A failed update drops Python metadata snapshots because device storage may already
have changed; restoring an old cell must reconfigure, not reuse a stale binding.
Fresh calls bypass result matching and clear the old snapshot; they publish a new
complete packet/snapshot only with `publish_fresh_cache=True` (default False).
Non-default CUDA streams are rejected. Counters `evaluation_count`,
`type_mapping_count`, and `configuration_count` expose actual work for profiling.

`tools/build_nep_backend.py` copies an external source tree into the build
directory, records source/library hashes, and builds a separate shared library.
It changes host `exit(1)` errors to exceptions, makes vector destruction
nonthrowing, and disables implicit `run.in`/DFT-D3 initialization and `neighbor.out`
diagnostics. Device-box patches change geometry access and neighbor invalidation,
not NEP descriptor/force formulas. The original checkout is untouched. GPUMD neighbor
capacity/density restrictions still apply to the internal-search route. The bridge was developed against
GPUMD commit `256ae010`; source API changes may need explicit adaptation.
Keep model files, binaries, source snapshots and machine-specific results
untracked. Preserve GPUMD's GPL-3.0-or-later notices when distributing the backend.

Legacy `neighbor.out` diagnostics are ignored by Git, as is
the entire `benchmarks/` tree. The validator defaults to `benchmarks/fast/nep_native`.
Result storage is cleared before actual evaluation and on all failed calls,
so failures cannot expose stale results. The PyDyn neighbor route validates
coordinate/cell finiteness. The internal route only validates the cell; neither
route scans all outputs for nonfinite values.

### External and shared neighbor contracts

New builds export `pydyn_nep_configure_types` and `pydyn_nep_compute_external`.
The latter accepts device AoS positions, int32 neighbors, int64 CSR row offsets,
FP64 Cartesian image offsets and a safe row-capacity bound. Packing filters the native
type-dependent radial/angular cutoffs and constructs SoA planes. The checked
snapshot patch skips `find_neighbor_list_small_box`, uses a dynamic stride,
and calls the existing explicit-displacement descriptor/force/ZBL kernels.
This route uses those kernels for all cell sizes, without their internal search
or fixed 2000-neighbor stride. Capacity grows without truncation; int32 plane
overflow is rejected. Floating-point accumulation order can differ from GPUMD.
The Python candidate cutoff has a small outward FP32 guard; native filtering
retains the model cutoff. Keep separate periodic images, including self images.

`SharedNeighborList.bind` gathers every explicit `NeighborRequest` before
attaching views and rejects unsupported or already-running components. A
trajectory-local master Verlet graph uses max cutoff plus skin. Exact geometry
snapshots gate refreshes; smaller cutoffs reuse the master geometry kernel's
squared distances and compact each selection mask once for all edge arrays.
Candidate topology is sorted once per rebuild; equal cutoff/list-type views
share arrays and CSR conversion. Arrays are borrowed read-only. Rebuilding and
consumer-specific constraints remain independent of force-result caching.
Consumers enforce image/MIC/capacity restrictions directly or through an exact
built-in view with the same declared contract. `NeighborRequest(image_mode="minimum",
max_neighbors=...)` declares full-PBC, FP64, unique nearest-image pairs with cell
heights strictly above twice cutoff. `NeighborView.find_minimum_pairs` reuses the
master's validated current cell, checks images/duplicates/capacity in one GPU pass,
and returns sorted int64 pairs. Equal requests share checked packets only at
identical geometry. Box changes revalidate cell constraints without requiring a
topology rebuild. Host box validation/transfer remains. Unknown providers retain
independent checks; a method name or user-provided trust flag is insufficient.

The built-in NEP shared path obtains CSR in one service query; arbitrary external
providers retain bounds/type validation. Sorted centers provide row boundaries
directly by GPU search. CSR capacity is the master candidate maximum recorded at
rebuild, a conservative upper bound rather than the current maximum row length;
no per-step capacity scalar download is required. Empty rows and neighbors
crossing a cutoff during Verlet reuse must preserve this bound. Exact geometry
matching remains at consumer boundaries to detect unannounced in-place edits.

The external NEP call never needs a host box; the current PyDyn Verlet service
still downloads box/PBC for validation and deformation bounds. Do not describe
the complete route as free of CPU transfers or synchronization. Search sharing
does not imply faster total MD: filtering, snapshots, CSR/SoA conversion and
explicit-image kernels must also be timed. Opaque backends need a real external
neighbor contract before participating, and force-composition rules are unchanged.
`tests/test_shared_neighbors.py` uses independent ASE image lists;
`tests/test_nep_external.py` compares native E/F/virial across cell/image modes,
ZBL, typewise cutoffs, empty lists and species changes. These tests are adapter
parity, not independent validation of NEP formulas or long-time ensembles.

CPU-only metadata/invalidation tests are in `tests/test_nep_contract.py`.
Optional GPU tests in `tests/test_nep_native.py` require `PYDYN_NEP_LIBRARY` and
`PYDYN_NEP_MODEL` (the fixture expects a Ga/N model). The GaN-specific
`tools/validate_nep_backend.py` checks GPUMD parity, all nine strain derivatives,
unwrapped positions and a 100-step trajectory; it also measures complete NVE
`Simulation.run` versus GPUMD with identical velocities and 50 warmup steps.
That command launches GPU work; run it deliberately, with background load
recorded. Native parity tests validate the adapter rather than an independent
NEP implementation. No performance result on an older driver establishes the
timing of a changed upstream driver.

## Real HotPP integration checks

Run `tests/gpu_checks/hotpp_consistency.py` separately from pytest because the
shared test fixtures intentionally mock Torch. The checker compares identical
weights through ordinary MiaoForceModel and PreparedInference, plus an eager
FP64 model with independently constructed ASE `(i,j,S)` edges. It checks cache
reuse, coordinate mutation, `publish_fresh_cache`, complete virial tensors and
small moving NVE/NVT/NPT trajectories (including thermostat/barostat state).
Its optional TorchScript input must have exactly the same state tensors as the
eager input. NPT must actually change the cell. Compare every frame, not only the
last frame; record input/source hashes and keep machine-specific reports untracked.
Small interrupted validation runs are not throughput or statistical-ensemble tests.

## Design Principles

- Runtime array data lives in CuPy. Convert to NumPy only at boundary APIs such
  as ASE I/O.
- Use canonical force property names from
  [`pydyn/forces/properties.py`](../pydyn/forces/properties.py).
- Keep units explicit at input/output boundaries and use PyDyn internal units
  inside operators and force models.
- Prefer narrow protocols over global type coupling. The public structural
  protocols are in [`pydyn/protocols.py`](../pydyn/protocols.py).
- State extensions must be registered by descriptor and should carry enough
  metadata to reject incompatible reuse.
- Examples are part of the API surface. Add or update an example when a feature
  introduces a new workflow.

## Package Map

| Area | Files | Responsibility |
| --- | --- | --- |
| State and extensions | [`pydyn/state.py`](../pydyn/state.py) | Atomic arrays, ASE conversion, extension registry |
| Context and schedules | [`pydyn/context.py`](../pydyn/context.py), [`pydyn/schedules.py`](../pydyn/schedules.py) | Thermodynamic targets, pressure conversion, scheduled values |
| Dynamics driver | [`pydyn/dynamics/driver.py`](../pydyn/dynamics/driver.py) | Initialization, stepping, observer lifecycle |
| Ensembles and operators | [`pydyn/dynamics/ensembles`](../pydyn/dynamics/ensembles) | Operator-splitting dynamics |
| Dynamics initializers | [`pydyn/dynamics/initializer.py`](../pydyn/dynamics/initializer.py) | Velocity and canonical-spin momentum initialization |
| Monte Carlo | [`pydyn/mc`](../pydyn/mc) | Moves, sampler, standalone driver, embedded updater |
| Force models and routing | [`pydyn/forces`](../pydyn/forces) | Force property providers and evaluators |
| Minimization | [`pydyn/minimize`](../pydyn/minimize) | DOF adapters, FIRE, optimization driver |
| Neighbors | [`pydyn/neighbors`](../pydyn/neighbors) | CUDA and small-cell neighbor lists |
| Observers | [`pydyn/observers.py`](../pydyn/observers.py) | Logging, validation, trajectories, checkpoints |
| Plugins | [`pydyn/plugins.py`](../pydyn/plugins.py) | Optional runtime registration helpers |
| Examples | [`examples`](../examples/README.md) | Executable workflow documentation |
| Tests | [`tests`](../tests) | Regression and protocol matrix |

## Algorithm Subsystem Boundaries

`pydyn.dynamics`, `pydyn.mc`, and `pydyn.minimize` each own their algorithms and
drivers. Dynamics includes atomic MD, spin LLG, and TSPIN, with lazy public
exports. Importing the dynamics package, base operators, or plugins must not
load CuPy, Torch, or concrete GPU integrators.

The drivers share State and its extensions, contexts, force evaluation,
observers, and structural protocols. `Simulation` advances physical time by
`dt`; `MonteCarlo` samples in sweeps/attempts and has no physical-time field;
`Minimization` stops at generalized-force convergence or its iteration limit.
Embedded MC composes through the updater protocol without requiring a common
driver inheritance hierarchy.

`MTTKBarostatExtension.static_external_work()` retains a function-local import
of the dynamics external-work data type. State extensions remain in `state.py`,
so this cross-subsystem type dependency remains explicit.

## Simulation Lifecycle

`Simulation.initialize()` follows this order:

1. Validate ensemble context if the ensemble provides `validate_context`.
2. Resolve schedules into a `ResolvedSimulationContext`.
3. Run initializers.
4. Let each operator extend the state.
5. Validate required state extensions.
6. Validate required force properties.
7. Apply constraints.
8. Initialize optional updaters.
9. Initialize observers.

`Simulation.step()` resolves the context again for the current clock, calls
`ensemble.step(state, conditions, dt)`, advances time and step count, runs
optional updaters, then notifies observers.

This means scheduled target stress is evaluated at each step, while state
extensions are initialized once per `Simulation` instance.

## Force Property Protocol

A force provider can be a `ForceModel` subclass or any object satisfying
`ForceProviderLike`.

Rules:

- Declare `implemented_properties` when capability validation should be strict.
- In `compute(state, context, properties)`, write every explicitly requested
  result into `self.results` using the same canonical key.
- For `begin_compute()` caching, fully declare `cache_state_fields`,
  `cache_context_fields`, and `cache_parameter_key()`. `None` means unknown
  and disables default reuse; an empty set explicitly means no dependency.
  These declarations replace the old `cache_inputs_same` hook.
- Do not return ad hoc property names such as `"energy"`; use
  `POTENTIAL_ENERGY` or `MAGNETIC_ENERGY`.

Minimal force model:

```python
import cupy as cp
from pydyn import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class HarmonicForce(ForceModel):
    implemented_properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    cache_state_fields = frozenset(("r",))
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return (self.k,)

    def __init__(self, k):
        super().__init__()
        self.k = k

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return

        if FORCES in properties:
            self.results[FORCES] = -self.k * state.r
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = 0.5 * self.k * cp.sum(state.r**2)
        if VIRIAL in properties:
            self.results[VIRIAL] = cp.zeros((3, 3), dtype=float)
```

Use through `ForceEvaluator`:

```python
from pydyn import ForceEvaluator

force_evaluator = ForceEvaluator.from_model(HarmonicForce(k=1.0))
```

For mixed providers, use `ForceRegistry.register(properties, model)`.

Provider capability declarations follow instance attributes, then Python's
full MRO. `ForceModel.implemented_properties = []` is a compatibility placeholder
and does not declare an empty capability set; an explicit subclass empty list
does, while `None` leaves validation to returned results. Explicit registry
routes retain their existing precedence.

DPA4C is a version-scoped adapter requiring Torch 2.11.0 / CUDA 12.8. Upgrades
must revalidate DeepMD private runner/input APIs, graph ordering and dtypes,
energy/force/virial outputs, and fresh/cache equivalence with the target stack.
Keep metadata tests runnable independently of that stack; do not relax the
version guard without validating actual model execution.

### Optional accelerated force lifecycle

`ForceEvaluator.compute_fresh()` uses the provider's fresh method or requires
reliable `invalidate_results()` followed by ordinary compute. It raises when
neither capability exists. Invalidation clears results and input snapshots,
retaining independently managed neighbor/runtime resources. Full invalidation
also reaches providers with no State dependencies. Failed evaluations
through the evaluator discard the failing provider's partial results.

Exact snapshots copy only declared inputs and compare values, shape, dtype,
device, extension type, `N`, and parameter keys without numerical tolerance.
Extension inputs use paths such as `spin.spins`; context fields name context
attributes. Legacy spin direction, magnitude, and full moments share one
mutation domain, separate from `spin.momenta`. Parameter keys accept scalars,
arrays, and nested lists/tuples/dicts. After changing parameters or weights outside
the key, call `sim.invalidate_caches()`; rebuild compiled providers when changing
weights. Kinetic energy, kinetic virial, and full conserved energy are still
assembled from current momenta and extended state.

Optimized Verlet owns an independent force buffer and checks provider identity,
`N`, and parameter keys. It requires geometry-only forces without constraints
or hooks. After external geometry writes, use `sim.invalidate_caches({"r"})`
to notify both the integrator and providers.

`OptimizedMiaoForceModel` and `DPA4CForceModel` accept the constructor option
`publish_fresh_cache=False`. Enabling it publishes an exact snapshot after a
successful fresh evaluation for ordinary reads. HotPP publishes outputs already
produced by its runtime; DPA4C publishes only requested, materialized properties.
DPA4C validates published outputs immediately even inside a batch. The default
retains the original fast path and its `begin_batch()`/`end_batch()` checks.

### Operator request planning and mutation notifications

A concrete op class must explicitly set `planning_mode = "read_then_write"`
to opt in: all reads in `required_properties` must precede all writes in
`modifies`, and reads must concern only the current configuration. Backward
scanning unions requests per evaluator/provider until an input changes.
Evaluation still occurs at the original read, with unchanged op order and time
coefficients. Routing or declaration edits rebuild the plan. Unknown subclasses,
instance-level apply overrides, and the predictor-based `SIBSpinOp` remain
opaque; SIB still evaluates current and predicted configurations separately.
This version does not look ahead across steps, constraints, or arbitrary observers.

Updater `update()` returns changed fields: empty means no persistent change;
`None` or unrecognized fields mean unknown. Simulation notifies related evaluators
and the integrator immediately after each updater. MC proposal
`metadata["changed_fields"]` contributes to `sampler.last_changed_fields` only
after acceptance and commit. Rejections report no persistent change. Full-energy
trials invalidate after apply and before evaluation; rejection reverts and
invalidates trial results. Exact cached outputs of accepted trials can survive
the notification. `synchronize()` uses ordinary reads only for providers with
complete exact cache declarations; unknown adapters force a refresh.

### Verlet neighbor service

`VerletCudaNeighborList` builds a full or half GPU neighbor list at
`cutoff + skin` and filters each returned view at the requested physical
cutoff. It supports orthogonal and skew cells, mixed periodicity, integer image
shifts, changing cells, and explicit invalidation. The default safety check may
rebuild before an `every`/`delay` schedule would otherwise permit reuse.

Offsets are FP64 CuPy arrays and satisfy
`edge = state.r[j] - state.r[i] + offset`; `last_image_shifts` exposes the
corresponding integer images. Consumers must choose full or half lists according
to their own accumulation contract. Cached neighbor data is not checkpointed,
so restart readers should call `invalidate("restart")`.

## Ensemble And Operator Protocol

An `Ensemble` is usually an ordered list of `(operator, timestep_fraction)`.
Operators declare metadata:

- `required_properties`: force properties needed from `ForceEvaluator`.
- `required_extensions`: state extensions required before stepping.
- `modifies`: state fields or extensions modified by the operator.

Minimal operator:

```python
from pydyn.dynamics import Operator
from pydyn.forces.properties import FORCES


class MyMomentumOp(Operator):
    required_properties = (FORCES,)
    modifies = ("p",)

    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        state.p += dt * results[FORCES]
```

Minimal ensemble:

```python
from pydyn.dynamics import Ensemble, PositionOp


class MyEnsemble(Ensemble):
    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (MyMomentumOp(force_evaluator), 0.5),
            (PositionOp(), 1.0),
            (MyMomentumOp(force_evaluator), 0.5),
        ]
```

`Simulation.initialize()` validates `ensemble.required_properties` and
`ensemble.required_extensions`, so metadata is not just documentation.

## State Extensions

### Fused thermostat chains

NHC atomic/canonical-spin chains and the MTTK cell heat bath fuse each serial
recurrence in a single FP64 CUDA kernel. The three fourth-order weights,
subloop counts, forward/backward kicks, dummy endpoint and ensemble operator
ordering are unchanged. Atomic/spin kinetic reduction and momentum scaling
remain at each substep. Barostat kinetic energy is summed over the active
components before and after scaling. No fast-math/FMA contraction is enabled.
Kernels follow the current CuPy stream and keep chain state on the device;
checkpoint layout is unchanged. Noncontiguous/non-FP64 chain arrays retain
the original CuPy recurrence. Validation and DOF/scaling remain with operators.
`tests/test_chain_fusion.py` compares the retained recurrence across chain lengths,
subloops, negative timesteps, non-default streams and isotropic/directional/shear
NPT trajectories. This is numerical parity, not statistical ensemble convergence.

Extensions add optional state domains such as spins, thermostat variables, or
barostat variables.

Rules:

- Define a stable `descriptor`, for example `"spin"` or `"nh_thermostat"`.
- Extension names must be nonempty strings and cannot start with `_` or shadow
  existing State data, methods or properties. Registration failures leave the
  registry unchanged. Re-registering an existing extension name replaces it;
  removing an unregistered name is a no-op and cannot delete core State fields.
- Register through `state.register_extension(extension)`.
- Implement `copy()` so cached states and copied states are independent.
- Implement `configure_same_as(other)` so caches and reused simulations can
  detect incompatible configurations.
- For dynamic auxiliary variables, store configuration metadata separately from
  dynamic variables. For example, `NHThermostatExtension` stores thermostat
  masses and also the `t_tau`, `tchain`, target temperature, and particle DOF
  used to create those masses.

Use:

```python
spin = state.get_extension("spin", required=True)
```

`required=True` raises with a useful message if the extension is absent.

Fixed-spin temperature uses the direction-based estimator implemented by
`SpinExtension.get_spin_temperature`; `SpinMTTKNPT` delegates to it, including
its near-zero denominator behavior. Magnetic moment magnitudes must not
multiply this diagnostic for a direction-only Hamiltonian.

## Minimization Architecture

Minimization is split into three parts:

- `DOFAdapter`: maps a subset of state variables into optimizer coordinates.
- `FIRE`: updates coordinates from generalized forces.
- `Minimization`: owns the loop, force evaluation, convergence check, and
  observers.

Adapters declare `required_properties`, then project force-evaluator results
into their own DOF space. This keeps atomic, cell, spin, and composite
optimization under one driver.

Reference examples:

- [atomic-fire](../examples/minimize/atomic-fire/README.md)
- [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md)

`AtomDOF.set_x` and `CellDOF.set_x` may replace `state.r` / `state.box` with
views of the supplied coordinates. Old references and DLPack views do not track
replacement. Providers must reacquire current arrays and rebuild views/captured
execution when storage identity or layout changes; callers must not assume
stable geometry buffers across minimization steps.

## Monte Carlo Extension Architecture

The `pydyn.mc` core is deliberately structural and topology-agnostic. A
`MoveLike` validates a state and returns a `ProposalLike`; it does not know the
target distribution. `TargetDistributionLike` turns an energy difference into
a log target-weight ratio. The move alone supplies
`log q(current|trial) - log q(trial|current)`. `EnergyLike` supplies total
energy and may optionally supply a local difference. `MetropolisSampler`
combines these values in log space and owns scheduling, RNG, caching, and
statistics. None of these general protocols imports the canonical spin class.

### Proposal transaction

A pending proposal has exactly one terminal path:

```text
pending --apply--> applied --commit--> committed
   |                    |
   +------revert------> reverted
```

`PatchProposal` stores only affected array entries. It never copies the full
`State`. Repeated apply/commit/revert operations are errors. A rejection from
the pending state performs no write; a rejection after apply restores patches
in reverse order. Unexpected sampler errors attempt rollback, invalidate
provider caches, do not increment counters, and re-raise. Non-finite trial
energy is an ordinary deterministic rejection and cannot pollute the current
state or energy cache.

The local and full-energy paths have intentionally different ordering:

```python
# Current state is unchanged here.
current = energy.total_energy(state, conditions)
proposal = move.propose(state, conditions, rng)
delta = energy.delta_energy(state, proposal, conditions)

if delta is None:
    proposal.apply()
    trial = energy.total_energy(state, conditions)
    delta = trial - current
# Otherwise proposal is still pending and trial = current + delta.
```

On local acceptance, the sampler applies and commits the proposal and
invalidates the provider's old-state cache. On full-energy acceptance, the
provider already caches the trial state. A full-energy rejection reverts and
invalidates the trial cache. `synchronize()` must be called after an external
owner such as MD modifies the state.

`MetropolisSampler.state_dict()` serializes the cached energy, and
`load_state_dict` rejects a restored state whose energy disagrees with it.
Between embedded MC updates the cache is intentionally stale, so an embedded
checkpoint must either go through `MonteCarloUpdater.state_dict()` or pass
`state` and `conditions` to `MetropolisSampler.state_dict()`; both refresh the
cache from the current state before serializing. The refresh touches only the
energy cache, never the attempt counter or random stream, so continuation
stays deterministic. The updater snapshot is a versioned mapping of cadence
(`interval`, `attempts`) and nested sampler state; `load_state_dict` rejects
unknown fields, unsupported versions, and cadence mismatches before touching
the sampler.

`AttemptRandomStream` derives a NumPy generator from `(master_seed,
attempt_index)`. Move choice, proposal data, and the acceptance uniform for one
attempt share that generator. Moves must never use NumPy or CuPy global RNG.
Only small generated trial values are transferred to the state's CuPy backend.
Completed decisions advance the attempt index; exceptions do not.

### Adding a move or target

A new fixed-topology move should implement `name`, `validate`, `propose`,
`default_attempts`, and a serializable `state_dict`. Metadata must contain
enough old/new information for an optional local energy provider. Keep all
thermodynamic terms out of the move. A non-symmetric proposal reports only its
proposal-density ratio. A new target adds chemical potential, pressure,
Jacobian, or other ensemble terms independently in `log_weight_ratio`.

An atomic displacement move can patch one row of `state.r` with the same
transaction machinery. It must invalidate force and neighbor caches and leave
species, momenta, and every extension unchanged. Species exchange needs an
explicit policy for mass, charge, element-indexed parameters, momenta, and
extension data; changing only `atomic_number` is not a valid implementation.

Insertion/deletion and GCMC require a separate `StateTopologyEditor` design.
That editor must resize every core array, ask each extension how it inserts and
deletes entries, rebuild neighbor/force caches, support observers and
checkpoints with changing `N`, and retain complete deleted-particle records for
rollback. The target and proposal must also include chemical potential,
volume, particle-count factors, and proposal probabilities. Do not emulate
GCMC with the fixed-row patch class.

### Drivers and updater lifecycle

`MonteCarlo` resolves static canonical conditions and owns sweep counting and
observer calls, but has no `time` field. `MonteCarloUpdater` reuses the same
sampler in `Simulation`. Simulation initializes updaters after ensemble state
extensions, validation, force-property checks, and constraints. Each updater
runs after time and step counters advance for a complete MD step and before
observers. Adding no updater leaves the original conditions-resolution and
trajectory path unchanged.

The first implementation provides only canonical Cartesian spin displacement
and fixed-length rotation moves. Total-energy recomputation remains the
normative fallback. Local deltas and static neighbor topology improve a model's
cost but must never become correctness requirements. GPU code should avoid
full-array validation and host synchronization inside each proposal.

## Observers

Observers are callables that accept a simulation-like driver. Optional
`initialize()` and `finalize()` hooks are managed by the drivers.

Use built-ins when possible:

- `TableLogger` for scalar text logs.
- `ConsoleLogger` for terminal diagnostics.
- `HistoryRecorder` for tests.
- `StateValidator` for NaN/Inf checks.
- `TrajectoryWriter` for ASE trajectory output.
- `CheckpointWriter` for latest-state checkpoint output.

Custom observer:

```python
class MaxForcePrinter:
    def __call__(self, driver):
        if driver.step_count % 100 == 0:
            print(driver.step_count, driver.current_forces)
```

Observers should not mutate simulation state unless they are deliberately
diagnostic/control tools.

## Directional NPT Development Notes

`BarostatConfig` defines active cell components and coupling. Follow these
rules when changing NPT behavior:

- Active components must have matching target stress entries.
- A component requiring an axis also requires that axis to be periodic.
- Coupled normal components must use identical schedules.
- Static target stress can report a conserved energy; scheduled target stress
  returns `None` for conserved energy.
- Slab pressure is still a 3D stress normalized by full cell volume.

Examples and checks:

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)
- [`tests/test_npt_emt.py`](../tests/test_npt_emt.py)

## Plugin Registry

The plugin registry in [`pydyn/plugins.py`](../pydyn/plugins.py) is useful when
external packages want to register force or ensemble classes by name.

```python
from pydyn.plugins import ForcePlugin, register_plugin, create_force_model


class MyPluginForce(ForcePlugin):
    name = "my_force"
    version = "0.1"
    implemented_properties = []

    def compute(self, state, context, properties=None):
        ...


register_plugin(MyPluginForce, plugin_type="force")
model = create_force_model("my_force")
```

Plugin classes must inherit the matching plugin base, declare `name`, and pass
runtime `validate()`.

## Examples Policy

When adding a user-facing capability, add or update an example.

Use the current layout:

- `examples/minimize/...`
- `examples/dynamics/...`
- `examples/spin/...`
- shared inputs under `examples/assets/...`

Entrypoints should be named `run.py`, accept `--steps`, write outputs under an
`outputs/` directory by default, and document active degrees of freedom in the
local README.

## Testing Matrix

Run targeted tests while developing, then the full suite:

```bash
python -m pytest tests/test_forces.py -q
python -m pytest tests/test_ensembles.py -q
python -m pytest tests/test_examples.py -q
python -m pytest -q
```

Use [TESTING.md](../TESTING.md) for the current test-suite organization.

Add tests for:

- New canonical force properties and result validation.
- New operator metadata and required force properties.
- State extension copy/configuration compatibility.
- Simulation or minimization initialization failures.
- Physical trend smoke tests for new ensembles.
- Example smoke execution when the example is part of the public workflow.

## Contribution Checklist

Before handing off a change:

- Public API names are exported from [`pydyn/__init__.py`](../pydyn/__init__.py)
  when appropriate.
- Runtime arrays stay on CuPy.
- Units are either internal units or explicitly converted at the boundary.
- Force properties use canonical constants.
- Operators declare required properties, required extensions, and modified
  state fields.
- State extensions implement `copy()` and meaningful configuration comparison.
- Examples and docs link to the new workflow.
- Targeted tests and full `python -m pytest -q` have been run in a CUDA/CuPy
  environment.

### Optional execution adapters

Core dynamics does not import optional integration packages to discover providers or hooks.
Exact-class adapters register immutable trust checks and resident bindings; registrations
are frozen in prepared signatures. Unknown subclasses and method overrides keep checked
Python boundaries. Integrations own model serialization, history publication, geometry
validation and log scheduling. Physical resident NEP has an empty model/history binding.

Reference affine fallbacks copy returned arrays into resident buffers before the next
captured node, and consume an acquired force packet once. Chain helper overrides keep
the reference recurrence. CUDA source transformations check each expected token occurs
exactly once; unknown layouts fail before capture. Temperature ramp chain masses use
the reference target temperature while each substep resolves its current target.


## UFM provider contract

UFM owns immutable pair parameters keyed by unordered atomic numbers and
includes the energy-shift flag in its parameter cache key. It requires half
neighbors covering its maximum cutoff. Explicit image edges remain distinct;
periodic self-image edges are counted once. Unknown neighbor providers receive
full index, FP64-offset, image and duplicate-edge checks. Only the exact built-in
checked `NeighborView` may reuse its current-geometry packet checks. Species
snapshots are compared exactly before the single-species fast path is selected.
The energy shift changes neither force nor virial. UFM remains an ordinary
ForceModel with no TI or dynamics lifecycle dependency.


## Linear force composition contract

Composition is a ForceModel boundary; ForceRegistry continues to route each
property to one provider. Providers and their order are fixed, weights are
read-only and updated atomically between completed steps. Parameter keys include
all coefficients and child parameter keys; updating coefficients invalidates
wrapper and child packets. External invalidation and failures still reach every
child. Exact component dependencies determine wrapper caching and geometry-only
eligibility. Optional component-energy retention is fixed at construction.
Snapshot each child's requested outputs before another provider can overwrite
borrowed backend storage, then accumulate owned totals. Validate both children
and totals for FP64 shape/device/finiteness. Fresh calls and batch notifications
propagate to every unique child, including zero-weight ones. Unknown providers
keep checked execution; no native or resident eligibility is inferred for this
wrapper. Keep current ForceEvaluator helper identities intact when reusing shared
validation utilities; they participate in prepared execution signatures.
