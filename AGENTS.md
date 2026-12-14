# Repository Instructions

## Optional sampling and portable skills

- Install standalone pyGAS for optional sampling. Use `pygas.pydyn` for the
  provider and checkpoint APIs, `pygas.runtime` for sampling configuration, and
  `agents/skills/pydyn-sampling` for PyDyn execution. Use the standalone
  pyGAS project's skills for model development, export, analysis and GPUMD
  handoff. Keep PyDyn's ordinary installation and import path independent.
- Maintain CVs, bias algorithms, histories, model tooling and the PyDyn adapter
  in standalone pyGAS. Keep PyDyn integration changes inside its generic force,
  neighbor, hook and component-state contracts. Keep migration shims lazy.
- Dynamics hooks expose lifecycle/geometry events only; pyGAS owns histories.
  Evaluate candidates without committing, commit once after a completed step,
  before observers, and stop a failed hooked trajectory until fresh restoration.
- Bias force addition must not mutate borrowed physical force arrays. Use the
  provider invalidation API, including metadata bindings, and retain independent
  neighbor safety contracts, directly or through matching built-in checked views.
  Public runtime probes and unknown providers retain full input checks; only the
  internal checked-view bridge may reuse a current-geometry validation result.
  Runtime, history and providers belong to one trajectory. Keep exact checks
  against owned coordinate/cell snapshots, including in-place mutations.
  Benchmark geometry guards with candidate pairs on both paths and compare
  filtered versus candidate pairs in a separate run.
- Real sampling tests live under `tests/gpu_checks/sampling`; run with that
  directory as `--confcutdir` to avoid shared Torch mocks. Install standalone
  pyGAS to exercise the joint regressions. Run model, runtime and export tests
  in the pyGAS checkout.

- Bias providers compose through `LinearCombinationForceModel` with ordinary
  `ForceEvaluator` routing. Each registered bias is a trajectory-owned lifecycle
  hook, with independent history and one commit per completed step. Invalidation
  rehydrates the saved pre-deposition force packet without evaluating again.
  The standalone package owns the optional static TorchScript resident
  adapter. Require exact providers, the unit-weight composition and matching
  checked shared neighbors. Retain checked Python force and lifecycle
  boundaries for unsupported sampling configurations. Publish the native
  full-step packet before due logs and observers, with independent physical
  and bias storage. A same-step geometry refresh preserves the committed
  revision and log row. Restore physical state and the committed sampling
  packet before preparing the next plan.
- Components declare evaluator ownership through the pure `force_evaluators()`
  interface. Collect actual operator routes and declared owners by identity;
  drivers must not inspect updater internals. Validate properties per operator
  route and freeze ownership/routing in prepared signatures.
- Optional component restart uses paired `state_dict(state, conditions)` and
  `load_state_dict(payload, state, conditions)` methods. Preserve registered slot
  aliases, independently owned nested values, complete chain/reference metadata
  and the committed bias packet. Validate layout/clock before loading; lock after
  partial failure. Never instantiate checkpoint-provided classes or serialize
  execution plans. Component companions supplement atomic frames; complete biased
  MD restart also verifies physical identity and composition routing/weights.

## Complete driver checkpoints

- Save the configured trajectory as one versioned NPZ with typed arrays and JSON.
  Compare force routes, model contents, scientific configuration and shared slots
  before applying the saved state. Use the existing paired component methods.
  Save stateful physical providers once across all their routes and reject
  checkpoints missing their history. Include only stateful callbacks when
  comparing scientific registration order. FIRE initializes observers before
  restoring their history. Match physical real-valued controls by exact value.
  Preserve State identity, fail closed after a partial component load, and skip
  startup initializers on restore. The file must never choose executable code.
- Keep atomic frame extraction independent of the driver, ensemble, force model
  and GPU runtime. Read only the shared core arrays and step. Preserve physical
  units and missing momenta or masses when exposing velocities or converting to ASE.
- Publish periodic checkpoints after a completed MD step, optimization iteration
  or MC sweep, including its state-changing callbacks and deferred force checks.
  Replace the destination atomically. Restored built-in output uses new segments
  and the original global sampling cadence. Reserve one segment per writer,
  including outputs registered after restore, before opening or writing it.
  Reopen the same segment across FIRE runs. Preserve specialized restart APIs.
- Verify continuation using a real file and a fresh interpreter against a
  continuous trajectory. Check the first continued step, final state, and the
  next stochastic or deposition event where applicable.

## Repository hygiene and documentation

- Support Python 3.10 and later. Keep packaging metadata and installation guidance consistent with this minimum; use syntax and runtime APIs available on Python 3.10.

- Keep only portable project skills in the repository; personal environment setup skills and machine-specific paths stay outside the project.

- Keep generated output, logs, model weights/checkpoints, private-model artifacts, and machine-specific validation evidence untracked.
- The entire `benchmarks/` tree and GPUMD's `neighbor.out` diagnostics are ignored; keep reusable validation code under `tests/` or `tools/`.
- Keep internal reports, handoffs, review notes, and planning artifacts untracked, including `docs/superpowers/`.
- Document user-facing behavior in the user manuals and implementation contracts in the developer manuals; consult relevant sections as needed. Separate maintained design documents require the project owner's explicit approval.
- Record confirmed, reusable repository conventions and design invariants in the relevant `AGENTS.md` within the same change; replace superseded rules and omit temporary discussion or proposals.

## Testing

- Benchmark reference switches must use plain callables that do not retain arguments; recording mocks can keep historical device arrays alive and distort memory/allocation timings.
- Revision benchmarks must verify the imported package root. Restoring source files with older timestamps can leave incremental-build binaries stale; use a fresh build directory or force recompilation before recording source/library provenance. Reuse untracked compiled extensions across checkouts only after checking their corresponding sources match, and record library hashes. Measure combined gains directly; do not add percentages from separate optimization rounds. Report component gains separately from complete-step measurements; median shifts within between-run variation are not confirmed throughput improvements.

- TI example windows record raw component energies, path direction and input/model
  fingerprints. Analysis checks each sampled Hamiltonian and cadence before
  integrating. Distinct window seeds and two quadratures do not establish
  equilibration, independence or convergence. Real HotPP TI validation remains
  isolated under tests/gpu_checks and uses external, untracked weights.

- Real HotPP integration checks run as standalone scripts under
  `tests/gpu_checks/`: the shared pytest fixtures mock Torch. Compare identical
  weights and retain an independent ASE-neighbor/FP64 reference for E/F/virial.
  Match native_cuda coordinate and image-offset precision to the captured graph
  in both packing paths. Require the geometry64 extension ABI for FP64 inputs.
  Verify installed wheels outside the checkout with isolated Python imports.
  Keep login-node preparation GPU-free and offline builds network-free.
  Check allocated SM before building. Keep pre-Ampere acceptance native-only
  and distinguish architecture selection from actual GPU validation.

- Keep reproducible tests under `tests/` for public behavior, scientific definitions, and meaningful regressions.
- During feature development and fixes, run only the tests needed to validate the affected behavior. Batch related edits before testing; do not run the full suite after each edit or rerun passing tests without relevant changes or new evidence.
- The isolated real-Torch sampling subprocess includes native spin checks; allow up to 3600 seconds for it to finish before treating a timeout as an infrastructure failure.
- Before handing off a merge request containing code changes as ready for review, run the full suite once: `python -m pytest tests/ -q`. Fix failures caused by the change and rerun affected tests; repeat the full suite only when subsequent changes create broader regression risk.
- For documentation-only changes, check the content and diff without running code tests. Report actual test results and any environment blockers or skipped coverage in the merge request; do not describe an incomplete run as passing.

## Merge requests

- Agents may create branches, commits, pushes, and merge requests for requested work. Complete relevant verification and fixes, update the merge request, then hand off for review.
- Do not merge, enable automatic merging, or push directly to `main`; the project owner performs the merge.

## Force cache invariants

- NEPBatch owns one native engine for disconnected fixed-cell replicas. Keep
  directed image edges within their replica and retain trajectory-local
  neighbor safety checks and owned E/F/virial packets. The batch candidate
  ABI uses per-row cells and the original built-in neighbor methods.
  Overrides and older libraries use checked Cartesian-offset graphs.
  ParallelSimulation reuses ordinary NVE/NVT operators and lifecycle hooks.
  Require independent neighbor services and lock the group after partial
  integration failure. Measure throughput using paired complete-step timings.

- Candidate rows and images may persist until rebuild, while distances and exact geometry validity must be refreshed against current coordinates and cell. Native NEP applies its physical cutoffs to the whole candidate graph, including skin and larger shared requests. Preserve every image edge, row capacity and current-stream ownership.

- Linear force composition owns scaled totals and unscaled component snapshots.
  Copy each child's borrowed arrays before invoking the next. Weight updates are
  atomic between completed steps and belong in cache parameter keys; coefficient
  changes invalidate wrapper and child result packets. Invalidation, failures, fresh
  calls and batch boundaries still reach all children. Extra component energy
  is opt-in; unknown providers retain checked execution.

- UFM pair parameters are immutable and explicit by unordered atomic-number
  pair. Include its optional energy shift in cache keys; shifting energy must
  not change force or virial. Preserve distinct image edges and full validation
  for unknown half-neighbor providers. Only exact built-in checked views may
  reuse current-geometry packet checks.

- Shared neighbors are explicit and trajectory-local. Collect component cutoffs
  before execution, build at max cutoff plus skin, and preserve full/half and
  periodic-image semantics during filtering. Never deduplicate distinct images
  by atom pair. Identical views are borrowed read-only arrays; enforce consumer
  geometry/capacity contracts directly or through exact built-in checked views,
  with exact geometry invalidation. Unknown providers retain full checks. External
  NEP uses PyDyn search and native descriptor/force kernels; keep the GPUMD
  search route for compatibility and parity checks. Sharing search is not a
  claim of faster total MD or a change to force composition.
  Shared CSR capacity is bounded by the master candidate maximum from rebuild;
  retain this bound through cutoff crossings and empty rows. Reuse master
  distances and compact masks once. Trusted built-in CSR access must not remove
  validation from arbitrary external providers or exact geometry matching.
  Candidate count/fill output is contiguous by center. Row-local canonical sorting may mutate only fresh owned search arrays; retain signed int64 image ordering, every edge, global-sort fallback for oversized rows, and CSR boundaries until rebuild. The frozen global sort belongs to test/benchmark tooling only.
  Candidate CSR/images may persist until rebuild; native NEP must apply its own
  radial/angular cutoffs to the entire graph, including skin and larger requests.
  Minimum-image sampling pairs filter candidate edges directly at the request
  cutoff, preserve rebuild-time ordering and exact FP64 distance arithmetic,
  and check images/duplicates/active-row capacity before caching. Do not create
  full filtered views or Cartesian offsets solely for pairs; refresh distances
  after geometry changes even when topology is reused. The frozen filtered-pair
  reference belongs to test/benchmark tooling only, never production routing.
  Empty legacy external CSR graphs use N+1 zero row offsets and capacity one; avoid CuPy bincount on an empty index array.
  Materialize filtered views lazily. Fused snapshot equality remains exact and
  falls back for unsupported storage. Fused neighbor status must retain finite,
  species, displacement and cell checks. Default cell_policy='lammps' uses the
  corner-motion skin rule on large fully periodic cells; nonperiodic cells use
  Cartesian displacement. Keep the affine fallback for small/multiple-image or
  mixed-PBC cells, and the explicit 'deformation' option. Atom windings are fixed
  at rebuild; never hide whole-cell motion by rewrapping during safety checks.
  Reuse host cell metadata only after exact device comparison of the current box.

- The legacy `CudaNeighborList` extension launches on the CUDA default stream.
  Bridge nondefault CuPy streams before coordinate search and after output
  conversion so force providers see the same complete neighbor topology.

- Search may capture a bounded prefix per row during the count pass, but the count must include every image edge. Preserve original scan order, FP64 distance arithmetic and signed int64 winding reconstruction. Rows exceeding capture capacity must use the exact fill search without truncation or deduplication. Scratch is per-call/current-stream owned and bounded; small systems and sizes beyond the scratch budget retain two-pass search. Frozen two-pass references belong to tests/benchmarks only.

- Cell-bin preparation may fuse checked FP64 winding and bin/ID arithmetic, but retain matrix-product arithmetic, the strict finite and |fractional| < 2**40 guard, floor/subtract/scale/clip order, signed integer images, and current-stream status ownership. Fixed-length histogram counting is allowed only for internally generated, clipped IDs with a proven allocation bound; arbitrary IDs retain generic validation. Fully periodic bounds are constants; mixed/nonperiodic bounds still use coordinate extrema. Unsupported storage or bin ranges retain the generic path. Search, skin and rebuild rules remain independent.

- Exact geometry status reductions use per-call, current-stream-owned flags. Preserve numeric FP64 equality (NaN misses and signed-zero equality), every coordinate/cell/species element, integer widths, generic-storage fallback, and independent PBC/parameter checks. Frozen mask reductions belong only to test/benchmark tooling.

- Bin-local atom ordering may use atomic scatter only as an intermediate permutation. Restore ascending atom index in each bin before search, exactly matching stable global argsort and capture prefixes. Inputs must be the internal producer's matching IDs/counts/offsets; scratch and outputs are current-stream owned. Oversized bins or unsupported index ranges retain global sort.

- Row-local sampling compaction preserves candidate order and exact FP64 image-distance arithmetic. Count only active neighbors; check duplicate destinations across chunks, images and capacity before publishing/cache insertion. Scan row counts only, keep the error word outside the scan, and retain current-stream scratch ownership. Missing canonical rows/unsupported storage fall back to candidate-mask compaction; frozen reference switches stay in test tooling.

- Native NEP force arrays borrow engine storage; copy them before retaining
  historical results. Result invalidation must also clear its fixed-cell
  metadata binding. The backend uses the legacy default CUDA stream only.
  Ordinary NEP calls cache the full native E/F/virial packet against exact geometry;
  independently compared species/cell/PBC snapshots survive result invalidation.
  Engine replacement must reset metadata. NPT cell-only updates must not rebuild
  species mappings. Fresh calls must clear old snapshots and publish only when
  explicitly enabled. Bias additions must never overwrite cached physical forces.
  Device-box builds keep geometry and expanded-cell matrices on GPU; the host
  reads only integer allocation/dispatch status. Preserve host-library fallback,
  reject unknown snapshot patch layouts, and invalidate neighbor lists on cell
  changes. Failed device updates must discard metadata snapshots before retry.

- Distinguish unknown dependencies or mutations (`None`) from explicitly empty sets. Default force caching requires complete state/context dependencies and parameter keys, with exact input equality.
- Full result invalidation must reach every provider, including providers with no State dependencies. Cache snapshots must preserve container types and independently copy nested mutable inputs.
- Result invalidation must not replace independent neighbor-list safety checks. Optimized integrators must own saved forces and receive external state-mutation notifications.
- Property planning may expand requests only within explicitly declared read-before-write operators and provider input lifetimes; preserve operation order, time coefficients, and opaque predictor evaluations.

## Dynamics package boundaries

- Defer automatic cyclic garbage collection while Python submits a CUDA graph
  capture; old CUDA resource destructors must run outside capture. Restore
  the caller's GC setting on success, begin/end errors and body failures.

- Optional execution integrations use `pydyn.dynamics.resident_api` to register
  immutable exact-class adapters from their own package. Select only one public
  instance match and preserve embedded adapter ownership. Core provider/hook
  probes must not import optional packages. Freeze relevant registrations in
  instance-local signatures. Unknown overrides and public adapters rejected by
  resident preparation retain checked Python boundaries, including hybrid where
  supported. Match resident hook objects by identity. Invalidate stale host
  results before publishing through a public binding. Resident reference
  fallbacks preserve owned storage and consume acquired force packets once.
  Freeze the effective neighbor rebuild schedule so a checked query can create
  a default master at a public boundary without invalidating the plan. Partial
  native/hybrid failures require fresh restoration; native counters advance
  only after commit validation.

- Prepared execution is explicit and instance-local. Freeze operator structure and routing, but keep numeric arrays and thermodynamic targets live. Revalidate at public run/direct-step entry and after opaque callbacks; preserve request scopes, operation order, geometry notifications, failure locking and checkpoint restoration without plans. Trust built-in operators only against definition-time method identities; class and instance overrides must remain checked boundaries before subsequent work.
- Plain provider eligibility must work without importing the optional sampling or Torch stack. Plain ensembles may omit force_evaluator; device eligibility and opaque-boundary invalidation must preserve this contract. Device routes are identity-deduplicated from op_list; the ensemble evaluator only supplements compatibility checks and invalidation. Hybrid nodes retain their own evaluators. Resident binding requires exactly one actual operator evaluator and reports missing/multiple routes before allocation; preserve these reasons in hybrid preparation reports. Freeze the optional compatibility route in prepared signatures. Native resident execution owns its buffers, warms up independent data, and reports resident, hybrid and fallback coverage separately. Unknown operators remain checked Python boundaries; graph submissions are not kernel counts or throughput evidence.

- Generated prepared call sequences bind only internally generated numeric names, never user source text. Preserve request context entry/exit, exception unwinding, opaque validation and callback order; empty requests need no context manager. Bound request-method changes invalidate plans. Keep a bounded interpreted fallback and frozen interpreter/fragment references in tooling. Precompute only static kernel arguments; retain current-array and returned-force checks before launch.
- Prepared NPT momentum/position fusion is restricted to the exact built-in normal-only sequence and supported FP64 storage/providers/hooks. Preserve ordered arithmetic, original time coefficients, units, MTK correction, current stream and owned outputs. Fallback after obtaining a force packet must consume that packet without a second force evaluation. Compare generic, plan-only and fused complete steps independently; keep fusion-disable switches in tooling.

- Native prepared affine executors validate current arrays before allocation/launch, own outputs, preserve separate geometry publication and request scopes, and use the current CuPy stream. Fuse coefficient preparation only with identical ordered FP64 arithmetic and disabled FMA. Missing optional binaries retain CuPy; installed broken binaries raise. Keep actual launch counters separate from checkpoint/scientific state and benchmark native selection against the preceding CuPy route.

- Fused chain kernels preserve fourth-order weights, subloops, dummy endpoints,
  operator order and device-owned checkpoint state. Keep the reference recurrence
  for unsupported layouts and numerical regression; do not drop validation or
  replace integration substeps for speed. Honor the current CuPy stream.

- Atomic NHC kinetic preparation may fuse power/division but must retain CuPy power rounding (use pow(p, 2.0) with CuPy default compilation flags, not p*p), the CuPy sum and post-sum unit conversion. Recompute from current momenta for every fourth-order substep; do not substitute carried or analytically rescaled kinetic energy across substeps. Custom thermostat implementations and unsupported storage retain their original dispatch.

- Diagonal NPT affine flow may bypass the eigensolve only for built-in normal-only barostat configurations and supported FP64 arrays. Derive this from component semantics, never a tolerance on current rates. Preserve the spectral fallback for shear/custom configurations, the zero-rate limit, MTK correction, stream ordering and owned outputs; compare full trajectories and deposited-history restarts at existing tolerances.

- Direct normal-only NPT coefficients are per-call temporaries. Preserve normal-rate summation order, the active-axis MTK denominator and inactive-axis correction, source unit/division order, and owned outputs. Retain matrix preparation for unsupported storage/configuration and compare against both matrix and spectral references.

- Fused box-momentum drives retain full/shear component extraction, ordered active-normal MTK summation, coupling order, and multiply-before-add updates. Reuse existing kinetic virial, static external-work gradient and dynamic volume calculations; do not replace the external-work model with instantaneous target pressure. Custom configurations, overrides and unsupported storage retain the component reference.

- Static external-work gradient fusion retains the original CuPy pivoted LU, determinant sign/log/exp and singular status, tensor work model, current-stream ordering and owned output. Read mutable pressure/sigma each call; zero pressure is not a shortcut. Unknown LU interfaces/layouts, explicit linalg error checking and unsupported work/storage must fall back to the original expression. Keep frozen reference routing in test/benchmark tooling only.

- Dynamics drivers, velocity and canonical-spin momentum initializers, and
  ensemble/operator implementations live under `pydyn.dynamics`.
- Use `pydyn.dynamics` public exports or its implementation submodules for
  dynamics imports. Do not restore `pydyn.simulation`, `pydyn.initializer`,
  `pydyn.ensembles`, or top-level dynamics class aliases.
- Keep State and its extensions, contexts, force evaluation, observers, and
  structural protocols shared. Preserve lightweight package and plugin imports.
- Keep dynamics, Monte Carlo, and minimization driver semantics distinct;
  compose embedded MC updates through the updater protocol.

## Public state and thermodynamic contracts

- `State.from_atoms()` converts ASE atomic momenta to amu·Å/ps by default.
  `momentum_units="pydyn"` preserves explicitly supplied PyDyn values. Missing
  ASE momenta import as zeros. Checkpoint frame export uses the inverse conversion.
- Extension names must not shadow State data/methods or use private names.
  Replacing a registered extension is supported; removing an unregistered name
  must leave core state untouched.
- Force capability lookup follows instance declarations and the full MRO,
  ignoring only the base ForceModel placeholder. Preserve explicit empty and
  unknown (`None`) declarations and explicit registry routing precedence.
- Maxwell initialization rescales the full 3N momentum space before driver
  constraint projection; do not substitute reduced DOF before that projection.
- `State.volume` is nonnegative and remains a device scalar for a populated box;
  backend handedness/geometry validation remains independent.
- Fixed-spin `magnetic_moment` means dimensionless normalized magnetization.
  Spin NPT temperature reuses the extension's direction-based estimator and
  zero-denominator handling.

- Native prepared chain loops retain fourth-order times, current-state kinetic recomputation and the exact CuPy sum per atomic substep. Compile kinetic pow/division with CuPy-compatible default FMA flags separately from non-FMA chain recurrences. Validate all current arrays before mutation, own scratch per call/current stream, preserve validation and custom helper overrides, and invalidate plans when helper identities or weights change. Whole barostat loops may use one kernel; do not carry atomic kinetic energy between substeps. Verify actual chain calls and compare against the affine-only baseline using test tooling.

- Native thermostat scale/next-terms fusion must round and publish updated FP64 momenta before pow/division and preserve the separate CuPy sum on every substep; never replace it with scalar kinetic rescaling across substeps. Fused physical-plus-kinetic virial addition precedes component extraction with the original rounding; defer only built-in pure component extraction, preserving custom callback order and unsupported-storage fallback. Benchmark cumulative variants against a frozen pre-change source/binary on one GPU.

- Explicit device preparation owns resident state/extension buffers and preserves the State object identity. Arrays are live views; historical results require independent copies. Preparation/clearing may rebind arrays, and same-layout replacements import only at public boundaries. Shape/dtype/device/species/PBC/configuration changes invalidate plans. Never permit concurrent external writes, expose graph workspaces as historical force results, retry partial execution, or serialize graphs/pointers into checkpoints. Auto-mode array ownership remains unchanged.
- Resident thermostat graphs bind owned arrays directly and retain original CuPy reductions and fourth-order substeps without staging copies. Warmup uses independent data; capture never replays a live trajectory. The bounded FP64 BLAS/LU bridge must match verified CuPy arithmetic and preserve full tensor external work. Native loops use active-environment LibTorch, a versioned NEP candidate ABI and explicit stream dependencies. Report resident/hybrid/fallback coverage and every Python/readback boundary; explicit attach schedules and verified built-in observers determine native chunk boundaries; unknown legacy observers retain per-step dispatch. Verify original method identities for schedules, contexts, constraints and observer dispatch, including class-level overrides; later changes invalidate a prepared native plan.
- The PyDyn-owned masked_pairs_v1 protocol retains stable prefix ordering, per-row capacity, integer-image and duplicate checks before model execution. Invalid padding uses legal indices and must be masked before singular arithmetic; valid lengths remain device scalars. Legacy artifacts are not implicitly converted. Captured model outputs require independent boundary/history copies, and static commits revalidate all outputs. Checkpoint protocol metadata and model identity must agree across backends. Temperature ramps retain reference-temperature chain masses and resolve current targets each substep.
- Large parametrized trajectory comparisons must collect finished simulation cycles and release unused CuPy/Torch allocator caches between independent cases; GPU allocations alone do not trigger Python GC. Keep this cleanup outside benchmark timing windows and do not reduce fixtures or tolerances to hide accumulated-memory failures.

- Sampling scientific definitions and model evaluation belong to pyGAS. When comparing PyDyn and GPUMD, use identical model artifacts and matched LibTorch builds. Measure model execution, input handoff and complete MD costs independently.

- Resident thermostat graph lifetime and cross-stream ordering use the native DeviceGraph last-launch event, including launches from the C++ loop. Synchronize through that owner before releasing captured Python arrays; do not attach a second CuPy event to the native graph wrapper.

- Frontend callback schedules live in pydyn.observers and are shared by generic/prepared and resident execution. Simulation.attach wraps callback(sim) with a positive interval on total completed steps; no implicit step-zero invocation. Freeze registration, interval and wrapped callable identity in prepared signatures. Explicit schedules permit batching but never bypass post-callback validation, state publication, commit order or failure locking. Preserve per-step behavior for unknown/overridden legacy observers. Executable notebooks keep outputs cleared, portable inputs, explicit units and a model-free teaching route; original pyGAS artifacts remain external.

- Pointwise operator compilation lives in `pydyn.dynamics.compiler`. Lower only exact supported original methods or explicit immutable `PointwiseProgram` descriptions; never interpolate user CUDA/Python text. Preserve `op_list` order/time coefficients, FP64 operation order and explicit original FMA behavior. Force requests, geometry notifications, opaque callbacks and reductions are fusion boundaries. Preflight current device/layout/aliasing before writes, bind current pointers on every launch, and consume acquired forces only once on fallback. Compile/warm up independent scratch data and freeze program configuration in the execution signature. Report actual generated regions separately from the existing specialized resident NPT executor; fewer kernels do not establish whole-step speedup.

- Native NPT operator programs are lowered by `dynamics/compiler/npt.py` from actual `op_list` order and coefficients, not ten fixed indices. Keep source-index reports, explicit force/geometry barriers, exact runtime geometry checks, original reduction order and per-substep kinetic recomputation. Unknown/overridden operators or configuration methods must not enter a native plan, including through the legacy fixed-pattern fallback. Only known immutable provider routes permit prepare-time request coalescing. Graph slots and chain time arrays follow the compiled list; preserve state publication, callback, failure and checkpoint ownership contracts. Validate extension operator-plan ABI and never replace a running program. Benchmark the general native plan against the same-card frozen specialized backend separately from Python dispatch gains.

- Rejected optimization evidence is maintained in the developer manuals under negative optimization results. Do not restore staging thermostat graphs or native-plan momentum/position fusion without a changed premise and same-GPU paired throughput evidence. Native operator-plan ABI 4 uses one timestep per instruction and separate momentum/position nodes. Retain resident graphs and public compatibility contracts; historical null results for Python dispatch do not establish that shared arithmetic can be removed from the current resident backend.

- GPU suites that launch real-Torch/example subprocesses need a CUDA compute mode that permits parent and child contexts on the same allocated GPU. Use scheduler job exclusivity with shared/default CUDA compute mode, not EXCLUSIVE_PROCESS; cudaErrorDevicesUnavailable from a child is an allocation failure, not a numerical regression.

- Explicit state-only PointwiseOp may lower to a native NPT graph instruction. Preserve each coefficient, ordered stores and coordinate-write geometry boundaries; do not invoke Python per step or infer force validity from momentum changes. Capture on stable resident addresses after independent warmup, retain kernel/graph ownership, and record reduction slots independently of appended pointwise graphs. Reject overridden metadata/descriptors and freeze the immutable program in the plan signature. Unknown operations retain explicit fallback.

- Continuous and hybrid native programs share the instruction cursor. A Python boundary must be explicitly acknowledged after its checked callback succeeds; a failed or pending boundary cannot restart or replay a step. Step counters, sampling commits and observers remain outside mid-step resumes.

- Atomic NVE/NHC/Berendsen device plans use the common operator loop without pressure state. Preserve the atomic kick FMA and Berendsen power/sum/units, zero-temperature identity and clip-before-sqrt order. A registered eligible static pyGAS binding can use the same loop. Replacing a State extension invalidates resident bindings.

- Canonical-spin native nodes freeze the active mask and active DOF, but read current spins, momenta and validated inertias. Preserve ascending active-site compaction, inactive zeros, and a fresh original-order kinetic reduction for every thermostat substep. Magnetic providers keep checked Python requests and explicit hybrid reports; never substitute a whole Python step behind a native report.

- SIB native graphs retain the original component formula and own every captured prefactor/noise/predictor buffer through the last graph event. Preserve one CuPy random draw and two checked magnetic requests per SIB node, with an independent State.copy predictor and the same noise reused in both stages. Mid-step handoffs never commit history or observers; complete checkpoints preserve the supported trajectory-owned CUDA noise generator on a matching backend.

- Plain-provider eligibility checks must not import the sampling/Torch stack. The continuous native NEP neighbor adapter requires full three-dimensional PBC; other domains retain checked provider boundaries. Derive pressure resources from actual pressure operators rather than an ensemble label. Benchmark Heisenberg fixtures explicitly: CuPy axis-unique comparisons can dominate provider time, so a two-spin scheduling fixture is not a production-throughput proxy.

- Validate chain dimensions and storage before graph warmup/capture. Re-preparation refreshes canonical active DOF before freezing metadata; it must not silently reinitialize chain masses or history after a mask change.

- Exact-class pointwise registrations are immutable state-only IR contracts; no inherited registration or arbitrary source compilation. Freeze registration identity and effect validity in prepared signatures. Opaque local operators terminate property lookahead and fully invalidate providers before/after invocation; validate/rebind before cursor acknowledgment, retain geometry notifications, and lock partial failures even without sampling hooks. Static graph submission counts must not be reported as kernel counts or throughput evidence.

- Legacy registry compatibility adapters refresh live routes/capabilities/dependencies before cached or fresh requests; constructor-time dependency unions must not certify later provider routes. Prepared routing still remains frozen.

- Legacy composition must preserve opaque physical cache-policy overrides. Error hooks execute at checked failure boundaries rather than native MD; preserve their overrides and freeze their method identities in prepared signatures.

- Portable WSL helpers require caller-selected environments and derive site-packages from the active Python version. Keep machine-specific upstream validation archives out of the tree.

- The TI example analyser requires at least two retained samples and two nonempty blocks in every window, and finite means and standard errors. Reject invalid statistics before reporting free energy; this minimum does not establish independence or convergence.

- Fixed-nominal SIB fields use m=nominal_mu*vector even at nonunit midpoints.
  SpinExtension copies must preserve independently owned vector/magnitude/inverse
  arrays exactly and call subclass constructors with the original spins keyword.
  Zero-moment markers keep geometry and zero directions. Eager SOC freezes a
  private model copy while retaining fresh raw-moment gradients; request full
  magnetic_forces and publish SPIN_TORQUES=nominal_mu*F_m once. Filter validated
  full neighbor packets at the strict model cutoff using current FP64 geometry.
  Preserve directed edge order and distinct images. Never reuse HOTPP derived
  input dictionaries/graphs or substitute internal feature formulas. Legacy
  TorchScript spin models use scoped unoptimized execution for every request
  so earlier direction or geometry calls cannot drop later radial derivatives.
  Real Torch spin-field tests run separately under tests/gpu_checks/spin_fields
  to avoid Torch mocks.


- The native HotPP replay ABI is independent of the operator plan and NEP ABI.
  Only explicit native_cuda requests may probe or load HotPP's native library.
  Keep staged auto on Flash and native-only tests out of default sampling collection.
  Freeze compensated projections in resident signatures and distinguish
  enabled compensation in physical IDs and checkpoint identity. Preserve
  legacy disabled identities and omit the optional keyword when disabled.
  Keep the exact built-in staged provider, checked shared full view and model
  identity guards. Capture a private replay on independent geometry, own it
  through the last launch and allow checked observer inference to recapture
  independently. Native CUDA replay uses fresh_native() and keeps the private
  executable owner alive. Validate its handle and buffer identities at chunk
  boundaries. Compact all current FP64 physical image edges stably, pad
  every unused slot beyond cutoff and reject overflow before input writes.
  Only omit the count readback if the current candidate count proves the
  bound. Group checks within their existing boundaries only. Keep optional
  native I/O independent of biased execution and restart identity.
  Reuse validated cell metadata only on a complete FP64 device comparison.
  Keep the most recent validated cell separate from the Verlet build reference.
  Copy results into owned FP64 buffers. Never serialize CUDA graph handles.
  Rebuild after restore and verify energy, force and virial against same-weight
  FP64 inference with independently generated ASE neighbors.
