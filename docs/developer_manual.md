# PyDyn Developer Manual

[Operator compilation, fusion and adapter development](#operator-compilation-fusion-and-adapter-development)

## Explicit callback schedules

`Simulation.attach(callback, interval)` wraps `callback(sim)` in `CallbackObserver`. `scheduled_interval` and `due_observers` in `pydyn.observers` are the common scheduling authority for generic/prepared drivers and native chunk boundaries. Only exact supported observer implementations have skippable schedules; unknown objects and overridden dispatch keep their per-step semantics. Recognizing the schedule never makes the callback trusted: prepared structure checks and resident state publication still follow each invocation. The structural signature includes callback registration, interval, wrapped callable identity and dispatch implementation; arbitrary mutable closure contents remain runtime data. Preserve total-step scheduling, registration order, no implicit step-zero event, commit-before-observe and failure locking. Do not change the numerical kernels to implement frontend scheduling. See the [frontend reference](python_frontend_zh.md) and notebook for public behavior.


## Prepared dynamics execution

Prepared sequences of at most 128 nodes/requests now lower to a fixed Python call sequence built from numeric binding names, never user-provided source text. Bound request methods retain nested context-manager lifetimes; nodes without requests create no `ExitStack`. Hook trust decisions are made during preparation, while opaque callbacks still validate structure after returning. Large sequences retain the interpreter. The normal-only NPT fragment prepares static axis/count/time arguments once and checks all current arrays and returned forces once before launch; no device-array pointers, geometry validity or force validity are cached. `tools/_prepared_runtime_reference.py` and `_prepared_fusion_reference.py` freeze the earlier interpreter/fragment for paired benchmarking. Count Python calls separately from throughput timing; generated Python calls are still Python, not a native MD loop.

The optional `_native_npt` extension owns only static normal-axis/count/time metadata and Python allocator/type references. Each call obtains and checks current plain contiguous FP64 CuPy arrays and device before allocating independent outputs; no device pointers or coefficients survive calls. One CUDA launch per affine fragment computes ordered coefficients in block shared memory and then updates owned arrays with FMA contraction disabled. Cell and position results publish at their original separate geometry-notification boundaries; forces are requested in existing scopes and unsupported returned storage reuses that packet in the CuPy fallback. Kernels follow the current CuPy stream. Warmup uses separate dummy states, launch errors propagate to ordinary trajectory failure handling, and the executor never enters a checkpoint. Standard sequence/configuration/provider checks gate selection; physical force kernels remain outside this prototype. `tools._native_execution_reference.native_path(False)` disables native selection only in test tooling. `python -m tools.benchmark_native_execution` compares separately requested generic/CuPy/affine-only/native routes using supplied velocities and records actual native launch counts; collect fresh-process paired repeats and keep `--profile`/`--diagnostic` runs separate from unprobed timing.

The optional native chain executor binds fourth-order substep times during preparation. The barostat executes the complete recurrence in one current-stream CUDA launch; the atomic thermostat dispatches its substeps from C++, recomputes kinetic terms from current momenta, and calls the original CuPy sum for each substep. Kinetic `pow(p, 2.0)` is compiled separately with default CuPy-compatible FMA flags; chain recurrences disable FMA. Scratch is owned per call, and all current arrays are checked before writing. Original validation, dynamic targets/DOF, dummy endpoints and in-place chain ownership remain unchanged. Overridden chain helper methods fall back and become opaque boundaries; changing them or fourth-order weights invalidates a prepared plan. Warmup touches dummy state only. `tools._native_chains_reference.chain_path(False)` disables chain selection during preparation for an affine-only benchmark baseline; native chain counters verify actual execution independently of binary presence. The auto backend is not a complete C++ simulation loop, and reduced Python dispatch alone is not evidence of throughput improvement.

Prepared native thermostat loops may combine momentum scaling with generation of the next substep's kinetic terms. Round and publish each updated FP64 momentum before `pow(p, 2.0)/m`; retain one unchanged CuPy sum per substep and fresh scratch per call. The final substep only scales. No kinetic energy is carried analytically between substeps. The cell-drive kernel may add physical and kinetic virial per element before component extraction, removing the temporary total tensor. Built-in component extraction is deferred until fallback; custom component callbacks retain their original order. Unsupported storage retains the ordinary expressions.

`Simulation.prepare()` builds an instance-owned plan through `pydyn.dynamics._execution`; `compile_force_plan` still only expands property requests and never certifies cache validity. Prepared nodes bind operator dispatch, existing request scopes and geometry notifications. Public run entry, direct step entry and opaque callback boundaries validate structural signatures; unsupported ensemble overrides invoke their original step method. Scalar targets and array contents remain live inputs. No persistent pointers or compiled plan state enter checkpoints.

Normal-only built-in MTTK NPT may lower the first adjacent momentum/position pair into `pydyn.dynamics._npt_fusion`. One coefficient kernel and one flow kernel preserve the original half/full time coefficients, unit conversions, ordered MTK correction and FP64 arithmetic with FMA contraction disabled. Outputs own their storage. Force layout fallback uses `MomentumOp._apply_forces` with the packet already obtained, avoiding another force evaluation. Other force providers and unknown hooks remain barriers. Warmup uses scratch states only. Dynamic neighbor preparation, provider snapshots, chain evolution and bias commit remain independent.

Validate prepared/generic trajectories and deposited-history cross-mode restoration at existing tolerances. Benchmark generic, prepared dispatch only and fused preparation with fresh identical initial states; disable fusion only through tooling patches. Record preparation cost separately from uninstrumented complete-step measurements and do not infer throughput gains from an isolated fragment or a median shift within dispersion. This first implementation remains explicit and experimental.


English | [中文](developer_manual_zh.md)

This manual describes the architecture and extension conventions for PyDyn.
It is written for contributors adding force models, ensembles, state
extensions, minimizers, observers, or examples.

## Prepared and resident execution contracts

Device preparation collects distinct evaluator identities from `op_list`. The optional ensemble evaluator supplements compatibility checks and opaque-boundary invalidation; it does not select the resident force route. Hybrid force requests retain each operator's evaluator. Resident lowering and binding require exactly one operator evaluator; missing or multiple routes produce explicit fallback reasons before allocation, and hybrid reports retain the resident rejection reason. Prepared signatures also freeze the optional compatibility route.

`pydyn.dynamics._execution` freezes operator structure and routing in an instance-local plan. Public run/direct-step entry and opaque callbacks revalidate structure; numeric arrays and thermodynamic targets remain live. Generated call sequences bind only internal numeric names and retain request scopes, operation order, geometry notifications and exception unwinding. Native pointwise lowering accepts immutable supported programs, never arbitrary user source text. Unknown operators become explicit Python boundaries with provider invalidation and checked cursor acknowledgment; failed partial steps lock the trajectory.

The optional resident backend owns device state buffers, warms up on independent data and captures supported built-in graph nodes. Evaluate plain provider eligibility using only the core interfaces. The shared NEP candidate adapter requires full 3D periodicity and a versioned ABI. Registered integrations can provide a resident binding for supported cases. Other providers use checked Python requests. Reports distinguish executed native regions, hybrid boundaries and fallback. Restore the physical state before preparing a new plan. Verify ordinary and native complete steps, continuation and provider cache behavior separately.

For `_native_npt`, build with `PYDYN_BUILD_NATIVE_NPT=1` and a GPU-specific `CUDA_ARCHES`. Set `PYDYN_WITH_TORCH=ON` to include both `_native_npt` and `_native_device` in a wheel or source installation. Use `--no-build-isolation` with the active CUDA PyTorch toolchain, and use a fresh build directory after source changes or when switching these options. Binaries and benchmark results stay untracked. The default installation is independent of the sampling package.

## Batched NEP and independent trajectory groups

`NEPBatch` concatenates coordinates and full directed neighbor CSR data for
disconnected trajectories and makes one native E/F/virial evaluation per force
barrier. Each row uses its replica's fixed cell. Independent neighbor services
validate geometry and rebuild bounds. Replica providers publish owned force
packets with exact geometry keys. Batch ABI v1 uses integer images for built-in
neighbor implementations. Overridden methods and older NEP libraries use the
checked Cartesian-offset CSR path.

`ParallelSimulation` validates state binding, force routing, clocks, device,
operator layout, and disjoint replica storage. It reuses ordinary pre-step
logic, operator scopes, geometry hooks, and step completion. Operators advance
in lockstep. Each replica's observers run after that replica commits its step.
A partial failure invalidates caches and locks the group. Restart with fresh
simulations and rebind the new batch before its first force evaluation.

## Native NEP backend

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

The optional `pydyn_nep_compute_candidates` ABI replaces Cartesian offsets with
int64 image triples and a device FP64 row-major cell. Exact built-in Verlet lists
and shared views use this route when available; older libraries and arbitrary
providers retain the filtered-offset route. Candidate CSR rows and integer images
persist until topology rebuild. The native packer computes current image offsets
with the same non-FMA FP64 arithmetic, then applies the original FP32 type-dependent
radial/angular cutoffs. It must filter the entire candidate graph (including skin
and larger shared requests); candidate capacity remains a safe allocation bound.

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

Filtered geometry is materialized lazily: a NEP-only candidate query never builds
Cartesian offsets, selection masks or filtered CSR. Other consumers still get
their requested exact-cutoff views from the same validated graph.
The built-in NEP shared path obtains CSR in one service query; arbitrary external
providers retain bounds/type validation. Sorted centers provide row boundaries
directly by GPU search. CSR capacity is the master candidate maximum recorded at
rebuild, a conservative upper bound rather than the current maximum row length;
no per-step capacity scalar download is required. Empty rows and neighbors
crossing a cutoff during Verlet reuse must preserve this bound. Exact geometry
matching remains at consumer boundaries to detect unannounced in-place edits.

Geometry-only snapshots fuse exact FP64 coordinates, integer species and cell
comparison into one scan/reduction, retaining exact parameter/PBC/type checks.
Unsupported layouts use the general comparator; no approximate matching or
mutation-token assumption is allowed. Neighbor validation separately fuses
finite geometry, species, unchanged-cell displacement and cell-change flags into
one scan/status read.
The default `cell_policy="lammps"` uses a corner-motion skin budget on fully
periodic cells whose reference and current perpendicular heights strictly exceed
twice the candidate radius. For axis-aligned boxes the fixed zero origin makes
the lo-corner motion zero; use the hi-corner displacement. For general cells use
the sum of the two largest of the eight corner displacements. Clamp the remaining
skin at zero and rebuild at/above the guarded half-skin threshold. This implements
the rule described by LAMMPS `Neighbor::check_distance`, with PyDyn's conservative
roundoff guard and optional out-of-schedule safety checks.

Retain build-time atom windings and compare motion after subtracting their
current-minus-reference image offsets in a fused GPU scan. Do not rewrap each new
position for the check: that could conceal whole-cell jumps. No periodic dimensions
means only Cartesian atom motion matters. Small/multiple-image and mixed-PBC cells
fall back to the affine bound; a single-cell corner bound must not be applied to
arbitrary image multiplicities or unbounded nonperiodic fractional coordinates.
`cell_policy="deformation"` selects the former affine rule everywhere, and
`"rebuild"` rebuilds on every cell change. Shared services forward the selected
policy to their master. All policies use the same search, canonical image ordering,
exact snapshots and native NEP candidate ABI.
The external NEP call never needs a host box; the PyDyn Verlet service downloads
the box only when changed, for validation and deformation bounds. Host PBC is
read directly; device PBC still requires a download. Do not describe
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

### NPT + sampling performance work

This section records work on the earlier bundled sampling integration. Use it
as historical implementation and benchmark context. See
[Standalone pyGAS integration](#standalone-pygas-integration) for the current
execution and verification paths.

The baseline below was recorded against `6d1a464`; implementation status is listed separately. User-reported RTX 5090 timings for complete NPT + sampling steps
are 13.195 ms for PyDyn Shared and approximately 6.147 ms for native
GPUMD/GPU-Sampling. These measurements have not been independently reproduced.
The reported NEP, neighbor and cache/snapshot probes are 4.227, 2.036 and
0.684 ms respectively; their nesting must be established before attributing or
adding costs. The native complete-step timing uses a different probe setup.

1. **Paired diagnostics are available.** `python -m tools.benchmark_sampling_pairs` runs independent new/old trajectories with matching inputs, alternating their order. Uninstrumented complete-step timing is separate from synchronized diagnostic runs. Diagnostics record inclusive/exclusive wall stages and count actual `pydyn_nep_compute_candidates` versus filtered-CSR calls; they fail if the candidate route is inactive. The report records library/model/source identities, repeat dispersion, diagnostic p95 and probe overhead. These are wall measurements, not isolated CUDA kernel durations. Memory sampling distinguishes device usage (including other processes), CuPy pool usage and Torch allocation peaks; it does not establish exact total per-process peak memory. Reproduce the original production workload before attributing its historical gap.
2. **Candidate-to-sampling pairs are implemented.** `NeighborView.find_minimum_pairs` refreshes the shared candidate graph and applies the sampling cutoff directly. FP64 displacement and squared-distance arithmetic matches the ordinary filter, with FMA contraction disabled. A fused pass computes selection and minimum-image validity; stable compaction preserves the rebuild-time order and produces int64 pairs, with duplicate/capacity checks completed before publication (see item 16 for the row-local path). Capacity counts active sampling edges, not the larger master graph. Distinct images are never silently deduplicated. Only successful checked results enter the exact-geometry/request cache. Ordinary filtered views and Cartesian offsets remain lazy for other consumers. Geometry changes require new distance filtering even without a rebuild; public APIs and the sampling ABI are unchanged.
3. **Sampling lifecycle comparisons are fused.** On contiguous FP64 arrays on the current CUDA device, the bias guard compares its owned coordinate/cell snapshots in one GPU scan/reduction and reads one host status. It still compares exact values on every invocation, including in-place edits; unsupported layouts retain the separate `array_equal` fallback. NaN remains unequal, and the check follows the current CuPy stream. Snapshot ownership and creation times are unchanged. `--comparison geometry` benchmarks this guard against the frozen `512adb8` separate checks while using candidate pairs for both trajectories; diagnostics include guard and snapshot-copy costs. Cross-provider snapshot reuse remains pending: it requires an explicit internal lifetime preserving cell/species/PBC and parameter invalidation, unknown-provider checks, rollback and restart safety. A step index alone is insufficient because NPT substeps change geometry.
4. **Diagonal NPT affine flow is fused.** Built-in normal-only barostat configurations (isotropic, anisotropic or selected normal axes) use FP64 componentwise exponential evolution for positions, momenta and cell rows. The private dispatch derives diagonality from the configuration, not an approximate device-value check; shear components, custom configurations and unsupported dtypes retain `solve_linear_evolution` and its symmetric eigensolve. The fused kernels preserve the zero-rate `exprel` limit, negative substeps, MTK correction, current CuPy stream and independent output ownership. They do not change splitting, chain recurrence, force planning or checkpoint state. `tests/test_npt_linear_flow.py` compares scalar analytic solutions, the spectral reference, directional trajectories and fallbacks; real NEP sampling tests compare deposited-history trajectories and restarts at existing tolerances. The follow-up implementations in items 5–16 reduce candidate ordering, output validation, NPT coefficient preparation, exact comparison, atomic kinetic preparation, cell-momentum drive arithmetic, cell-bin preparation, bounded search capture, output stream handoff, static-work gradient postprocessing, stable bin-local ordering and row-local sampling compaction. Snapshot creation and cross-provider lifetime sharing are separate remaining investigations; evaluate further changes against independent uninstrumented full-step controls.

5. **Candidate rebuild sorting is segmented by center.** The count/fill cell search already emits contiguous center rows. For maximum row lengths up to 1024, a block-local bitonic sort orders each fresh row by `(j,Sx,Sy,Sz)` with signed int64 images and retains all duplicate keys and distinct images. The resulting CSR boundaries are reused until rebuild. Longer rows keep the global lexicographic sort. This private in-place operation accepts only owned search outputs, never borrowed views; it does not alter search geometry, guards, skin, capacities, rebuild schedules or exact snapshot invalidation. `tools/_neighbor_sort_reference.py` retains the old global sort for independent paired trajectories, and `tests/test_candidate_sort.py` checks empty rows, block boundaries, large signed images, duplicate retention and fallback.

6. **Sampling output bookkeeping avoids repeated host transfers.** For same-device plain CUDA tensors, contiguous FP64 outputs of at most 131072 elements are packed into at most 1 MiB of temporary storage and checked with one finite reduction. Larger or heterogeneous outputs retain individual reductions with batched scalar-flag readback. Failed packed checks recheck original tensors to locate the first invalid field. Required output shapes/dtypes/devices are still checked, CPU/mixed-device/subclass tensors retain serial validation, and the first failing field is reported in dictionary order. No validity is cached: both speculative evaluation and commit recheck mutable outputs. The adapter reuses its fixed virial permutation only on the same device and CUDA stream; converted virials still own their reordered storage. Histories, clones, transaction order and checkpoint content are unchanged. `tools/_sampling_outputs_reference.py` retains serial checks and per-call index creation for regression and complete-step benchmarks.

7. **Normal-only NPT flow prepares axis coefficients directly.** Supported built-in configurations with contiguous FP64 operands compute three exponential/exprel pairs from box momentum and mass in one small kernel. A second kernel applies box, position or momentum evolution without constructing a rate matrix, velocity array or scaled-force array. Momentum retains the ordered normal-rate sum and the `active_count * N` MTK denominator, including inactive axes; source division/unit conversion precedes multiplication by timestep and exprel. Coefficients are fresh on every call, never reused across geometry/state updates. Shear/custom configurations, overridden rate builders and unsupported layouts retain the matrix/spectral paths. `tools/_npt_coefficients_reference.py` restores matrix preparation for paired trajectory and benchmark checks.

8. **Exact geometry comparison reduces to a status flag.** Checked contiguous FP64 force-cache and sampling snapshots use a parallel block comparison and a per-call status scalar, avoiding a full boolean mask followed by a separate reduction. Floating equality remains numeric: NaN never matches and signed zeros match. Same-dtype integer species retain all bits; PBC, parameter, extension, dtype, shape and device checks stay at their existing boundaries. Unsupported storage retains generic comparison, and every call initializes its own flag on the current stream. `tools/_geometry_reduction_reference.py` retains the former mask reductions for paired validation.

9. **Atomic thermostat preparation fuses elementwise kinetic terms.** Built-in NHC operators with supported contiguous FP64 arrays calculate `pow(p, 2.0)/m` in one elementwise kernel, retain the same CuPy sum, and perform the post-sum energy conversion inside the following chain kernel. Every fourth-order substep recomputes kinetic energy from current momenta; no value is carried between substeps. Chain weights, recurrence, dummy endpoint, scaling, validations and checkpoints remain unchanged. Custom operators, instance overrides and unsupported storage retain the original preparation. `tools/_thermostat_kinetic_reference.py` provides that preparation for paired validation.

10. **Cell-momentum drive arithmetic is fused.** The checked built-in path retains the existing total/kinetic virial, static external-work gradient and dynamic-cell volume calculations. One small kernel then extracts normal or symmetric shear components, subtracts external work (or volume times a dynamic target), applies the ordered active-normal MTK correction and configured coupling, and updates cell momentum with FMA disabled. Static nonhydrostatic work is never replaced by instantaneous pressure. Unknown configurations, component/coupling overrides and unsupported arrays retain the original component arithmetic. Inputs remain borrowed read-only; only the existing cell momentum is updated. `tools/_npt_drive_reference.py` provides the unfused arithmetic for exact component tests and full-trajectory benchmarks.

11. **Cell-bin preparation fuses winding and bin arithmetic.** The existing FP64 fractional-coordinate and Cartesian wrapping matrix products are retained. A checked kernel combines finite/range validation with integer winding generation, then a separate kernel preserves subtraction, scaling, floor, clipping and int64 cell-ID packing with FMA disabled. The bin kernel also counts internally generated, clipped IDs into a bounded int64 histogram, avoiding generic bincount range readbacks; arbitrary IDs retain generic validation. Invalid fractional coordinates still fail before a graph is published; status storage belongs to each call and the current stream. Fully periodic bounds are constant zero/one, so unused extrema need no device reduction/readback; mixed and nonperiodic cells retain actual extrema. Unsupported storage and bin ranges use the original array operations. Search distance arithmetic, periodic-image enumeration, sorting, cutoffs, skin and rebuild rules are unchanged; item 12 describes count-pass capture and conditional fill. `tools/_cell_prepare_reference.py` retains the original preparation for exact graph and trajectory comparisons.

12. **Search captures a bounded row prefix during counting.** For 128–65,536 atoms, the count kernel retains up to 64 neighbor/image records per atom in at most 64 MiB of current-stream scratch while continuing to count every edge. Rows within capacity are packed directly into CSR in the original scan order; overflowing rows use the original exact fill search. Explicit images, FP64 cutoff arithmetic, signed int64 winding reconstruction, sorting and rebuild rules are unchanged. Smaller systems and larger scratch requirements retain two-pass search. `tools/_cell_capture_reference.py` freezes the prior two-pass builder for exact graph and trajectory checks. This trades temporary memory for avoiding repeated distance calculations; it does not introduce a neighbor-count limit.

13. **Sampling output stream handoff is grouped.** After the existing Torch virial reorder, exact contiguous FP64 tensors on the current shared CUDA device establish one producer-to-consumer event dependency if the streams differ. Each output then transfers through its own DLPack capsule, retaining Torch storage ownership, borrowed bias/force aliases and independently owned reordered virial. Equal streams need no event. Tensor subclasses, alternate layouts/dtypes/devices and conjugate/negative views retain the generic per-tensor conversion. Model, finite-value and commit checks are unchanged; no host readiness token or unmanaged pointer is introduced. `tools/_output_handoff_reference.py` retains individual stream negotiation for controlled tests and benchmarks.

14. **Static external-work gradient postprocessing is fused.** The checked contiguous FP64 path retains CuPy's original pivoted LU factorization, then combines determinant sign/log/exp postprocessing and the two 3×3 products in one current-stream kernel. It preserves singular status, the tensor external-work model, live pressure/sigma mutations and independent output ownership; zero target pressure never bypasses the calculation. Unknown LU signatures or result layouts, explicit linear-algebra error checking, custom work objects and unsupported storage retain the original expression. The frozen expression in `tools/_work_gradient_reference.py` supports matrix, nonhydrostatic/shear trajectory and deposited-history restart comparisons. Full-step paired timings, rather than the matrix microbenchmark, determine acceptance.

15. **Cell contents use stable bin-local ordering.** Trusted internally generated IDs, counts and offsets first scatter atom indices into bins; a current-stream bitonic sort then restores ascending atom index within every bin. This produces the same order as the original stable global `argsort`, so candidate scan order and bounded-capture prefixes are unchanged. Scratch and output belong to the call. Bins exceeding 1024 entries or unsupported index ranges retain global sorting; empty tables return owned empty int32 storage. `tools/_cell_bin_reference.py` preserves the prior builder for exact graphs and independent trajectory comparisons. Arbitrary external CSR is not accepted by this private producer shortcut.

16. **Minimum-image pairs compact by candidate CSR row.** The checked path scans each row in candidate order, packs selection bits and computes active counts while checking explicit-image MIC consistency, duplicates across warp chunks and active-row capacity. Only row counts undergo a prefix scan. The error word is outside that scan; total size and error status share one host read before allocating/publishing pairs. A second kernel emits int64 pairs in original order without a global selected-edge index array. FP64 distance arithmetic, exact geometry snapshots and per-request caches remain unchanged. Missing canonical CSR rows or unsupported storage retain candidate-mask compaction; unknown providers keep their independent checks. `tools/_pair_compaction_reference.py` freezes the previous method for tests and benchmarks.

Performance acceptance remains per change: report stable component reductions separately from uninstrumented complete-step results. A lower complete-step median within between-run variation is not confirmed throughput improvement. Small status-read or scalar-dispatch microbenchmarks alone do not justify changing snapshot ownership or removing exact comparisons. Cross-provider snapshot lifetime reuse remains a separate investigation.

Acceptance requires native E/F/full-virial parity at existing tolerances,
independent ASE `(i,j,S)` neighbor checks, cutoff crossings, empty lists and
capacity failures, cell/image modes and supported fallbacks, in-place edits,
real CV/bias NPT execution, hill deposition and checkpoint continuation.
For performance, compare uninstrumented steady-state complete steps using the
same inputs, NEP/CV artifacts, device, cutoffs/skin, ensemble, timestep and output
cadence. Record warmup and GPU background load; run at least five paired repeats
and report median/p95, force evaluations, rebuilds, candidate/active edge counts,
synchronizations and memory use. Use exclusive-stage profiling or a CUDA timeline
for diagnosis and report probe overhead separately. Kernel-only or NEP-only
gains do not establish complete-step gains. Keep machine-specific raw reports
and artifact hashes in ignored output directories, not in maintained docs.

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


## Standalone pyGAS integration

The optional provider lives in `pygas.pydyn`. The standalone package owns model
definitions, compilation, export, sampling histories and the PyDyn-side bias
checkpoint format. PyDyn owns the force composition, evaluation, neighbor
services, lifecycle notifications and component state collection.

### Build and select the execution path

Install both packages into the same CUDA environment. `PYDYN_WITH_TORCH=ON`
adds both native modules to a PyDyn wheel built with `--no-build-isolation`.
The external adapter registers against `pydyn.dynamics.resident_api` when
`RESIDENT_API_VERSION == 1`. Standard PyDyn provider discovery works
independently of pyGAS. To check the active combination, instantiate the
external provider before `prepare(backend="device")` and inspect the reported
native fragments and boundaries. [Install and assemble a simulation](user_manual.md#native-pygas-sampling)

| Preparation outcome | Integration boundary |
| --- | --- |
| `resident` with the static TorchScript fragment | LibTorch model and NEP candidate evaluation within the native loop. Python publishes the full-step runtime state and handles due logs and observers. |
| `hybrid` with the static TorchScript fragment | Native force evaluation with per-step Python handoff for an opaque observer. |
| `hybrid` with checked force requests | Supported native numerical operations call the standard providers and hooks at explicit boundaries. Examples include eager, MetaD or nonunit weighting. |
| `fallback` or ordinary execution | The usual PyDyn force provider and pyGAS hook, with local preparation when available. |

Eager, AOTI and history-dependent sampling use the checked provider route.
Artifact admission, model compatibility and available hybrid operators determine
whether a particular configuration can run and what the report shows.

### Checked force provider and lifecycle

`PyGASForceModel` uses PyDyn's `ForcePlugin` and `SimulationHook` interfaces.
Build a `LinearCombinationForceModel` from physical and bias providers, expose it
through `ForceEvaluator` and register each bias instance once as a hook. Hook
validation checks that the actual force-consuming operator routes reach it.
`BiasRuntime` in `pygas.runtime` owns history and OPES state. Evaluation creates
an owned, revision-tagged candidate. Commit advances one complete step after
integration and before observers. Initialization publishes a step-0 force packet.
The next force request after geometry notifications uses the resulting position
and cell. Failure locks the hooked trajectory.

Additive composition keeps physical arrays independent and uses standard provider
invalidation. The external hook's cache generation tracks the current force
packet so repeated queries and restart can reuse the pre-deposition force.
Native NEP continues to use its CUDA default-stream contract.

The sampling request declares minimum-image semantics and its capacity. Only an
exact built-in `NeighborView` with that request may supply checked pairs. Its
current-geometry validation replaces repeated adapter sorting/image inversion
and runtime geometry-finiteness/index/capacity scans. The private runtime entry
still enforces shape/device, total edge capacity, step/history and output checks.
Public `BiasRuntime.evaluate` always performs full input validation. Unknown
providers and `debug_neighbor_checks=True` use the strict adapter/runtime path.
Species are compared against a GPU copy of the configured atom order, avoiding
per-evaluation downloads and Python tuple creation. Exact geometry guards and
CUDA stream synchronization remain. Checked-vs-strict trajectories and full-state
restarts are covered by `tests/gpu_checks/sampling/test_checked_neighbors.py`.

### Resident static sampling contract

The adapter accepts one original NEP provider and one original pyGAS bias
through the exact built-in `LinearCombinationForceModel`, both with unit
weights. The bias is the sole hook and both providers use matching views of
the same checked neighbor service. The adapter supplies the original
TorchScript model for `static` with `pairs_v1`, whether loaded from disk or
compiled in memory. Provider, route, model and configuration checks take
place during preparation and at the execution boundaries. PyDyn owns the
native execution resources, and pyGAS owns the model and the runtime state.

The native loop runs the model and its autograd derivatives using dynamic
device pairs. It validates bias, CV, force and full virial and applies the
original virial permutation using separate physical and total buffers. The
driver invalidates stale force caches and the adapter publishes the committed
packet and clock to pyGAS at segment exits. When due at the same step, sampling
logs precede observers, which run in registration order. A geometry edit at a
public boundary refreshes the packet with the same committed step and revision.
The log row records the packet before observer edits.

### Checkpoint publication and restoration

`pygas.pydyn.save_checkpoint` uses the component collector and writes the
physical state, complete thermostat and barostat state, and committed sampling
packet to one atomically replaced Torch file. The loader validates the
configuration, force routes, weights, physical identity and model fingerprint
before restoration. Start with fresh provider and simulation objects. Restore
the packet on initialization and prepare fresh execution resources if using a
device plan. Plan resources and native counters are local to the execution.

### GPU-Sampling ABI reference

Inspected 2026-09-18: sibling GPUMD `GPU-Sampling-dev`, commit
`3332787be85bb9d57af00c7518967f372a28bc27`, source paths
`src/main_sampling/gas-metad.cu`, `gas-opes.cu`, `gas-model-runner.cu`.
Uncommitted changes were confined to `FFS_src/FFS_WORKFLOW_MANUAL.md` and
`FFS_src/remote-runner/`; those were preserved and do not affect this source check.
Geometry is row-cell Angstrom FP64; edges are directed int64 pairs; outputs are
scalar eV, eV/Angstrom force and nine virial values in
xx,yy,zz,xy,xz,yz,yx,zx,zy order, mapped to PyDyn's full 3x3 tensor.
GPUMD evaluates bias before adding a scheduled hill and skips deposition at step 0.
OPES uses its separate eight-tensor state and explicit step ABI. Actual saved-model
validation remains required; C++ source inspection is not an MD parity test.

### Verification

Set `PYDYN_NEP_MODEL` to a Ga/N potential and `PYDYN_NEP_LIBRARY` to the built
backend to enable `tests/gpu_checks/sampling/test_nep_cache.py`. Its four-step
MetaD/NPT regression compares the shared route against uncached GPUMD search,
checks five physical evaluations and one type mapping, and checks restart
agreement at absolute tolerance 1e-10. This is a short regression, not evidence
of ensemble convergence or bitwise equality between neighbor backends.

Install standalone pyGAS and use a real CUDA environment to run the joint
tests independently of `tests/conftest.py` mocks.

```bash
python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q
```

`test_external_pygas.py` compares ordinary PyDyn execution of eager,
in-memory TorchScript and saved `.pt` through the same external provider. It
checks full-step commits, observer ordering and restart with a shared-neighbor
view. Initialize a task with the standalone `pygas-manage-workspace` skill,
then run `python -m tests.gpu_checks.sampling.run_cuda workspace/TASK --dual` to
exercise saved TorchScript and AOTI with a matching CUDA toolchain.
Use `--reuse-artifacts DIR` to check existing saved artifacts. Run model, runtime
and export regressions from the pyGAS checkout.

For the resident regression, supply a Ga/N NEP and the candidate ABI v1
library through `PYDYN_PAIRS_MODEL` and `PYDYN_PAIRS_LIBRARY`. Run
`test_resident_pygas.py` in the same isolated sampling test directory with the
optional native extensions. Its MTTK NPT trajectories check ordinary and
resident TorchScript, full virial, full-step logs and callback refresh,
checkpoint restart, and checked hybrid execution for eager, nonunit and MetaD.

For independent checked-neighbor regressions, set `PYDYN_PAIRS_MODEL`,
`PYDYN_PAIRS_LIBRARY` and `PYDYN_PAIRS_STRUCTURE`, and run `test_nep_pairs.py`
against a structure with a suitable 3 Å engineering CV. The frozen
`ae2ad15` filtered-pair implementation in `tools/_sampling_pairs_reference.py`
provides a test and benchmark reference.

### Resident device execution

`_resident_state` allocates before publishing instance-owned state and extension
buffers. `_resident_execution` gates supported configurations and compiles graph
segments on independent warmup data. `_native_device.ResidentProgram` releases
the GIL around the supported continuous NEP integration loop, including the
eligible static TorchScript route. Configuration, layout and model changes
invalidate the plan. Numeric array inputs stay live.

The thermostat graph retains CuPy kinetic reductions and fourth-order substeps. A bounded cuBLAS bridge uses the verified FP64 GEMM selection and pivoted batched LU for kinetic virial and static-work gradients; it does not replace determinants or tensor external work with zero-pressure shortcuts. Affine kernels write only resident-owned outputs, preserve ordered MTK arithmetic, and disable FMA contraction. Native control reuses existing CUDA cell-bin/search/sort/pair kernels, signed integer images, strict cutoffs, capacity checks and exact snapshots. The controller retains the large-cell corner-motion skin rule, the small-cell affine bound, and the explicit deformation/rebuild policies. Nondefault rebuild schedules retain Python. NEP is called through candidate ABI v1 on the legacy default stream; borrowed physical forces remain separate from total/bias storage. Device-to-host geometry, allocation, rebuild and validation decisions are explicit C++ boundaries, not removed checks.

An eligible hybrid plan lowers supported MD nodes and calls the standalone
provider through explicit Python boundaries. The provider uses pyGAS model
execution for eager, TorchScript and AOTI. It owns the DLPack handoff, tensor
contracts, geometry checks and independent history results. Validate the actual
execution report for the selected provider, ensemble and extension.

Build the optional target using active-environment Torch CMake paths, CUDA and C++ ABI checks. Missing extensions may fall back; installed binary mismatches fail. The backend report must distinguish native coverage from per-step Python observers and other hybrid execution. Preparation never advances the trajectory or commits history. Clearing waits for in-flight work and detaches live state; restoration clears plans. Keep old staged-graph and native-chain baselines in isolated test checkouts. Measure unprobed blocks, synchronized diagnostics, cProfile and node-visible CUDA traces separately; count real NEP calls and copies, and report graph/allocator memory independently from logical buffers. No intermediate performance gate replaces complete-path validation.

Native thermostat graph teardown synchronizes its own last-launch event before releasing Python-owned capture buffers; cross-stream replay also uses that same event, with no duplicate CuPy event lifetime.

### Typed pointwise operator compiler

`pydyn.dynamics.compiler` separates immutable expression IR, bounded CUDA emission, operator lowering and effect-based region partitioning. `PointwiseOp` uses the same program for standalone and prepared execution. The initial IR describes component-local FP64 arithmetic and ordered `r`/`p` stores; field names and intrinsics are a fixed alphabet, and labels never enter source code. Each program is limited to 32 stores, depth 32 and 256 expression nodes; a region is limited to 8 operators and a conservative 96-operation fusion budget. Oversized individual programs remain separate kernels. These limits bound generated code, not measured register occupancy or automatic tuning.

Original base operators are recognized by exact type and definition-time method identity. Unknown providers and overridden operators remain checked external nodes. A force packet is acquired at the original first-node request boundary; later force/property requests split the region. Geometry-writing operators terminate regions when hooks are installed, preserving notification timing. Region fallback is permitted only before any region write, with an already acquired force packet consumed once. Pointwise custom programs have no provider calls or hidden hooks. The existing request scope can enclose the pure arithmetic after its first force request; no subsequent provider call is moved into it.

Code generation uses explicit round-to-nearest FP64 intrinsics and disables implicit FMA contraction. The base momentum lowering explicitly retains its original kernel's FMA; host timestep/unit scaling remains ordered. C++17 hexadecimal literals preserve FP64 constants. Warmup uses independent scratch state; arrays and force pointers are rebound at each launch on the current CuPy stream. Overlapping spans, unsupported device/dtype/layout and missing forces are rejected before writes. Outputs update the same state arrays as the original base pointwise operators; borrowed physical force storage is never written. Program identity/configuration participates in prepared-plan validation. No compiled plan enters a checkpoint.

Generated pointwise regions run through the prepared dispatcher. The device backend also provides the native NPT operator program described below, with existing reduction graphs and per-operator kernels as explicit nodes. Explicit state-only PointwiseOp programs can enter that native program as individual graph nodes; arbitrary Python operations and custom reductions still remain outside it. Kernel-count reductions alone are not complete-step throughput evidence.

### Effect-bearing native NPT instruction IR

`compiler/npt.py` lowers each recognized original operator to an immutable instruction carrying source indices and actual substep lengths. Momentum and position remain separate instructions. Preparation can coalesce known native NEP force requests within a geometry lifetime. Explicit geometry instructions invalidate the native packet, and force instructions retain exact coordinate/cell checks. The C++ `ResidentProgram` executes validated opcodes within a native run segment. Graph slots, pressure-chain time arrays and drive coefficients come from the actual operator list, including repeated entries and asymmetric pressure subloops. Global reductions retain the original CuPy capture order, unit conversions and per-substep kinetic recomputation.

The optional device extension exposes `operator_plan_abi=4`; incompatible installed extensions require rebuilding. `configure_plan` validates opcodes/resources once and refuses replacement after installation or execution. Compilation/warmup uses independent scratch data, capture does not replay live state, and failures never replay a partially executed reference path. Native storage, model identity, stream handoff and checkpoint contracts remain those of the resident backend. Definition-time operator and barostat method identities prevent an override from silently taking a compiled route; rejected eligibility must not be bypassed by the legacy fixed-pattern resident route. That compatibility route is retained for unsupported integration combinations and test-only baseline comparisons, not exposed as a production performance switch.

### Negative optimization results and cleanup policy

These are historical paired comparisons, not cumulative gains across revisions. The fixture is GaN 27,648 atoms, NEP plus engineering umbrella, NPT 300 K / 0 GPa / 1 fs, skin 0.3 A; five fresh-process pairs, 20 warmup and 200 timed steps on one GPU. An unconfirmed result is workload-specific, not proof that an approach can never help.

| Attempt | Complete-step evidence (ms/step) | Disposition |
|---|---|---|
| Stage thermostat state into a graph workspace | 7.004 to 6.983; standard deviations 0.027/0.040; 16 extra D2D copies per step | Remove the unused staging `ThermostatGraph`. Retain graphs bound directly to resident state. Fewer submissions alone do not justify restoring staging. |
| Fuse momentum/position in the native NPT instruction table | Separate 5.055, fused 5.067; deviations 0.044/0.048 | Remove the lowering, second timestep field and interpreter branch; private instruction ABI is now 2. Standard NPT has 14 instructions including boundaries. Existing affine kernels used by auto/compatibility execution remain. |
| Fixed Python call sequence / early local fusion alone | Generic 8.842, plan 9.047, fused 8.798; no confirmed gain | Do not repeat this as an independent speed project. Keep structural validation, force planning and fallback infrastructure used by subsequent backends. |
| Mode-specific affine coefficients | Slower by 0.025–0.049 in all five pairs | Previously reverted; do not reintroduce the same specialization. |
| Thermostat scale/next-terms and virial-add fusion | 7.032 to 7.014, below deviations 0.023/0.029 | No independent throughput claim. Keep the arithmetic currently reused by the effective resident backend; historical Python-dispatch results are not an ablation of that backend. Isolate dependencies and remeasure before removal. |
| Analytic umbrella replacement / padded-capacity model path | Conflicts with the current original-pyGAS-model ownership boundary | Analytic implementation removed; retain original models and legacy protocol compatibility. Model replacement is not MD-engine acceleration. |
| TorchScript graph optimization | Same-model GPUMD off 4.003, on 4.217 | Remains disabled. Reassess only with changed models/toolchains and restart validation. |

Retain the composable native plan: about 5.067 versus specialized C++ 5.068 and Python dispatch 6.950. NVE/NVT pointwise compilation has separate positive evidence and is not removed because the extra NPT fusion failed to help. Existing safety checks, original models, auto-mode behavior and checkpoint compatibility remain intact.

Before retrying a negative result, identify a changed premise such as removed state copies, bottleneck share, input size, model or toolchain. Freeze the reference, alternate same-GPU complete-step pairs, and separate probes/traces from throughput measurement. Confirm gains only when all five pairs improve and the median shift exceeds the larger between-run standard deviation. Keep raw reports and frozen experiments under ignored `benchmarks/`; do not add production switches for rejected routes.

Explicit PointwiseOp uses opcode 8: bounded code generation compiles a standalone kernel, warms independent state, and captures submissions bound to resident arrays. C++ replays the graph without per-step Python apply/launch calls. Each segment retains its generated kernel and allocation pool. Resource slots and the force-reduction slot are recorded separately rather than inferring the last graph. Require original effect metadata and modifies descriptors; overrides cause fallback or invalidate an existing plan. Coordinate writes retain explicit geometry instructions; reduction/history boundaries are not crossed.

### Ordinary atomic instructions (device ABI 4)

The lowering stage separates operator semantics, resident state binding and force-provider requests. Atomic position and momentum use the existing FP64 pointwise generator, including the original explicit momentum FMA. The atomic NHC graph binds its own chain without a pressure extension. Berendsen captures the original power, sum and unit order and clips squared scaling before square root. Zero kinetic temperature selects identity on device. The target and DOF semantics must be built-in.

Pressure resources are allocated only when needed. A no-bias NEP program skips pair selection and model evaluation, owns its physical-force copy and retains current geometry checks. The common native cursor requires acknowledgment after a Python boundary succeeds; it never replays a partial step after failure. All captured inputs must remain owned until the graph's last event completes.

### Layered native operator coverage

All 14 concrete built-in/explicit operators have native numerical nodes. A node
may contain a generated kernel or a captured sequence of kernels and reductions.
Continuous resident execution covers supported shared-neighbor NEP configurations
in ordinary NVE, NHC NVT, Berendsen NVT and normal NPT. The static TorchScript
adapter extends that loop to eligible pyGAS sampling. Other sampling
configurations, magnetic providers and CuPy RNG use checked Python boundaries.

| Concrete operator | Path | Remaining boundary or restriction |
|---|---|---|
| `base.PositionOp` | NVE/NVT | none within the NEP resident path |
| `base.MomentumOp` | NVE/NVT | checked force boundary for other providers |
| `BerendsenTemperatureOp` | Berendsen NVT | temperature validation in hybrid mode |
| `NoseHooverChainThermostatOp` | NHC NVT/NPT | chain validation in hybrid mode |
| `MTTKNPTBarostatOp` | normal NPT | temperature validation in hybrid mode |
| `npt.BoxMomentumOp` | normal NPT | checked virial boundary for other providers |
| `npt.MomentumOp` | normal NPT | checked force boundary for other providers |
| `npt.PositionOp` | normal NPT | geometry hooks retain their positions |
| `npt.BoxOp` | normal NPT | geometry hooks retain their positions |
| `PointwiseOp` | supported atomic lists | explicit state-only IR; no arbitrary Python |
| `TSPINDriftOp` | TSPINNVE/TSPINNVT (hybrid) | checked magnetic provider remains external |
| `TSPINKickOp` | TSPINNVE/TSPINNVT (hybrid) | MAGNETIC_FORCES request |
| `TSPINNoseHooverChainThermostatOp` | TSPINNVT (hybrid) | active-domain/chain validation |
| `SIBSpinOp` | SpinLLG/SpinNVT/SpinNPT (hybrid) | one RNG draw, two magnetic requests, independent predictor |

`_hybrid_execution` binds numerical graphs in the actual `op_list` order, then the same instruction cursor used by the continuous executor submits successive nodes until a Python boundary. Boundary records identify the original operator index, properties and real/predictor state. Python calls the original checked provider interface under the property-planning scope, imports allowed replacements, validates the frozen structure and acknowledges the boundary. Failure locks the cursor and trajectory; no reference replay is attempted. Time/step updates, updater calls, sampling commits and observers occur only after the complete step, in the driver’s original order. Unknown operators, overrides and custom ensemble steps retain their original implementation.

Canonical spin masks and active DOF are frozen; changing them requires preparation again. Spins, momenta and checked positive finite inertias remain runtime inputs. Active rows retain their original ascending order, inactive rows remain unchanged, and every thermostat substep recomputes the original kinetic reduction. SIB retains the existing component formula, one `cupy.random.randn(N, 3)` call and the same noise for both field evaluations. Its predictor uses an independent `State.copy()`; no normalization formula is substituted. Captured prefactors, noise and predictor buffers remain owned throughout graph replay. A saved raw resident array is a live view; copy it to retain history.

Restore supported sampling checkpoints with matching model identities and
force routes, then prepare the desired execution mode. SIB segmented
comparisons use the same initial CuPy random state. Confirm a speedup with
five paired full-step measurements that all improve, with a median
difference larger than either route's between-process standard deviation.
`tools/benchmark_native_execution.py` supports `--ensemble nve|nhc|berendsen|npt`.
`tools/benchmark_layered_spin.py` reports magnetic-provider evaluations and
Python handoff counts on a small, explicitly labeled fixture.

Spin timing fixtures are explicit: `benchmark_layered_spin --fixture bulk32` uses the 32-site validation system; `--fixture pair` uses a two-site system to bound the reference Heisenberg provider’s expensive axis-unique comparisons. Each paired run uses the same fixture and parameters. Neither tiny-fixture result establishes large-system throughput. Canonical-spin cross-mode state restoration is tested with independently owned `State.copy()` snapshots; it does not add a new disk checkpoint format.

Validate chain storage before capture or warmup, including when preparation follows a repaired input. Re-preparation refreshes canonical active DOF before freezing metadata; callers remain responsible for compatible chain state after changing the active domain. The small spin fixtures did not demonstrate throughput gains from hybrid execution. Native numerical coverage is retained as an explicit experimental capability, not promoted to the default.

## Operator compilation, fusion and adapter development

This chapter describes the current interfaces. Examples assume an existing `pydyn.dynamics.Simulation` named `sim`, before trajectory advancement, with a valid model, structure and GPU environment. They demonstrate interfaces, not new physical integration schemes. See the preceding coverage table for supported built-in operators.

### 1. Select execution explicitly

`op_list` remains the assembly interface. Entries are `(operator, coefficient)` and execute in list order with `sim.dt * coefficient`. Preparation does not select a different ensemble or reorder the algorithm.

| Call | Purpose | Limit |
|---|---|---|
| No preparation | Original generic execution | Original operator/ensemble methods |
| `prepare(optimize=True, backend="auto")` | Prepared dispatch and eligible pointwise fusion | May remain Python-driven |
| `prepare(optimize=True, backend="device")` | Request resident state and native instructions | Actual result may be resident, hybrid or fallback |
| `prepare(False)` | Publish state and clear the plan | Does not roll back the trajectory |

```python
from pydyn.dynamics.compiler import format_execution_plan

report = sim.prepare(backend="auto")
print(format_execution_plan(report))
sim.run(1000)
```

Choose `device` to request the supported continuous native backend. It is not a more aggressive pointwise-fusion switch: native nodes may replay multiple kernels and reductions. Preparation performs normal initialization if necessary, but warmup/capture use independent data. Structure, registrations, coefficients, device or layout changes require preparation again; numerical values and supported schedules remain runtime inputs.

### 2. Understand fusion and reports

The pointwise planner combines adjacent eligible programs while preserving order and coefficients. A region currently accepts at most eight programs, with a conservative 96-expression-operation budget when appending another program. Subsequent force/property requests, opaque operators and position geometry notifications when hooks exist terminate regions. Reductions and neighbor traversal are outside this IR.

| Report entry | Meaning |
|---|---|
| `fused_kernel` | Multiple pointwise programs in one generated kernel |
| `standalone_kernel` | One generated pointwise program |
| `native_numerical_nodes` | Native nodes, potentially containing multiple kernels |
| `python_operator` | Local Python operator in a hybrid plan |
| `boundary` | External boundary retained by the pointwise planner |
| `execution_type` | Actual resident, hybrid or fallback coverage |
| `instruction_range` | Half-open hybrid instruction range |
| `graph_submissions` | Static per-step graph submissions for that hybrid node, not kernel counts |

Continuous native reports also use instruction names such as `atomic_momentum` and `force_request`. Optional fields differ by backend; do not infer fixed graph slots. Fewer submissions do not establish a throughput gain.

### 3. Define new pointwise operators directly

Use one immutable program for standalone and compiled execution. This scaling example demonstrates the API; it is not a thermostat.

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field

scale = PointwiseOp(
    PointwiseProgram((Store("p", field("p") * 0.99),)),
    label="ScaleMomentum",
)
# Select the insertion point according to your actual integrator.
sim.ensemble.op_list.insert(1, (scale, 1.0))
report = sim.prepare(backend="device")
```

`field("r")` and `field("p")` load the current atom/component; `field("m")` loads its mass. Stores execute in tuple order and later statements see earlier writes. Supported public reads are r/p/m, writes are r/p, and `timestep()` is the local scaled timestep. Expressions support addition, subtraction, multiplication, division, negation, `exp`, `expm1`, `sqrt`, and explicit `fma`, with finite real constants. No arbitrary source strings, cross-atom indexing, reductions, RNG, neighbor traversal or spin-extension stores are supported.

The internal IR has a force field for built-in momentum lowering; public `PointwiseOp` and `register_pointwise` reject programs reading force. Custom force consumers must retain the checked provider interface rather than capturing an old force pointer.

```python
from pydyn.dynamics.compiler import timestep

drift = PointwiseOp(
    PointwiseProgram((
        Store("r", field("r") + timestep() * field("p") / field("m")),
    )),
    label="ReferenceDrift",
)
```

Do not insert a second drift into an existing integrator without deriving the algorithm. Units are not inferred. Preserve force-to-momentum conversion and ordered FP64 arithmetic; explicit `fma` can round differently from separate multiply/add and must agree with the reference.

### 4. Register an existing Python class

```python
from pydyn.dynamics.ensembles.base import Operator
from pydyn.dynamics.compiler import register_pointwise

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    modifies = ("p",)
    required_properties = ()
    required_extensions = ()

    def apply(self, state, context, dt):
        state.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
sim.prepare(backend="device")
```

The registrant guarantees numerical and side-effect equivalence for every instance. The framework checks method identity and effects, not mathematical equivalence. Writes must match `modifies`; property/extension requests must be empty. Registration matches exact classes only, does not propagate to subclasses, and re-registration invalidates plans. Overrides fall back or invalidate a prepared plan.

Programs are class-level static definitions: they do not read mutable `self.factor` values. For per-instance constants, construct separate `PointwiseOp` programs, then prepare again after replacing a program. Keep unsupported runtime-dependent logic in Python. Registering a pointwise class does not require editing the C++ loop.

### 5. Retain unsupported operations as local Python nodes

```python
class CustomMomentumOp(Operator):
    planning_mode = "opaque"
    modifies = ("p",)

    def apply(self, state, context, dt):
        state.p = state.p.copy() * 0.99
```

Unregistered operations become local Python nodes in eligible hybrid lists; supported neighbors remain native. Do not falsify metadata to force compilation. If mutations are unknown, use `modifies = None`, not an empty tuple. Opaque nodes terminate property lookahead and fully invalidate provider results before/after invocation. The framework validates/rebinds allowed replacements before acknowledging the cursor, retaining position/cell notifications for unknown mutations. Providers without invalidation support cannot enter this local hybrid route.

```mermaid
flowchart LR
    A[Native nodes] --> B[Python boundary]
    B --> C[Invalidate and call original apply]
    C --> D[Invalidate, validate and rebind]
    D --> E[Acknowledge and resume native nodes]
    C --> F[Failure: lock trajectory, no replay]
    D --> F
```

Mid-step boundaries do not advance time, commit history or call whole-step observers. Partial failures remain locked after clearing the plan. Resident arrays are live views; retain history with `.copy()` or `State.copy()`. No concurrent external writes are permitted. Graphs, pointers and cursor positions are not checkpoint payloads.

Whole-step overrides, lists without native nodes and unsupported layouts retain their original path. When a sampling setup misses resident eligibility, use a hybrid plan if its numerical operators support one. Measure complete steps to quantify the cost of the Python handoffs.

### 6. Extend complex native nodes

Reductions, chains, spins and force adapters remain built-in implementations, outside the public static registry. Extend the existing instruction framework rather than adding ensemble-specific loops.

| Source | Responsibility |
|---|---|
| `pydyn/dynamics/compiler/ir.py` | Immutable expressions, supported fields and size checks |
| `pydyn/dynamics/compiler/registry.py` | Exact-class registration and effect/method checks |
| `pydyn/dynamics/compiler/planner.py` | Pointwise lowering, signatures and fusion boundaries |
| `pydyn/dynamics/compiler/codegen.py` | Ordered FP64 generation, layout preflight and launch |
| `pydyn/dynamics/compiler/npt.py` | Actual-list atomic MD instruction lowering; historical filename |
| `pydyn/dynamics/_hybrid_execution.py` | Numerical segments, Python boundaries and reports |
| `pydyn/dynamics/_resident_execution.py` | Resident state, NEP and optional static model connection |
| `pydyn/dynamics/resident_api.py` | Public optional resident provider registration and binding |
| `pydyn/dynamics/native/instruction_cursor.h` | Shared cursor, boundary acknowledgment and failure |

Declare original implementation identities, state requirements, effects and request timing. Validate before mutation; compile/capture only independent scratch. Own captured inputs through the final graph event. Preserve CuPy/Torch/NEP stream and output ownership contracts. Version private binary interfaces when changed and reject incompatible extensions.

### 7. Validate correctness and performance separately

Run affected tests during development and the full suite once before delivery. Real GPU tests belong on allocated compute nodes with compatible extensions and parent/child access to the job's GPU.

```bash
python -m pytest tests/gpu_checks/native/test_operator_registry.py       --confcutdir=tests/gpu_checks/native -q
python -m pytest tests/ -q
```

Cover identical-initial-state reference trajectories, coefficients, preparation side effects, registration/structure invalidation, array replacement, geometry notifications, opaque lookahead barriers and failure without replay. Use profiling/call counts to establish that native segments do not secretly invoke Python `apply()`. Retain tolerances and check force/virial definitions and ownership where relevant.

For throughput, alternate five fresh-process pairs on one GPU with 20 warmup and 200 timed steps. Synchronize only interval boundaries; run probes, call profiling and timelines separately. Record preparation cost, actual force calls, Python boundaries, graph submissions and trajectory errors. Claim gains only when all pairs improve and the median shift exceeds the larger between-run standard deviation. Keep raw data under ignored `benchmarks/`. This interface extension does not supply a new fusion performance result or revive previously rejected optimizations.

### Optional execution adapters

Put the ordinary Python force provider and its optional resident adapter in the
package that owns the force implementation. The ordinary `ForceEvaluator` path
uses the provider's usual runtime dependencies. The adapter declares
which of that provider's configurations the PyDyn device loop can execute with
equivalent force and lifecycle semantics. Load the adapter before calling
`prepare(backend="device")`. PyDyn discovers adapters through registration and
leaves loading the optional package to the caller.

Check the `pydyn.dynamics.resident_api.RESIDENT_API_VERSION` capability when
loading an adapter. Version `1` means the current shared-neighbor NEP path with
an optional static `pairs_v1` TorchScript artifact. If the module is absent or
the capability is unsupported, use the ordinary provider. Device preparation
still checks the optional numerical and LibTorch device extensions for the current
CUDA/PyTorch environment, the NEP candidate ABI, the checked shared neighbor service, full 3D PBC and
supported contiguous FP64 state and operators. Inspect `execution_type` and
`fallbacks` in the preparation report.

#### Registration example

This package adapter handles a single unit-weight NEP component used through an
ordinary evaluator. It has no bias model, hooks or component publication. Pass
an existing exact `NEPForceModel` with the usual shared-neighbor configuration
to `make_evaluator()` and use that evaluator for the simulation's force route.

```python
from pydyn import ForceEvaluator, LinearCombinationForceModel, NEPForceModel
from pydyn.dynamics import SimulationHook
from pydyn.dynamics.resident_api import (
    RESIDENT_API_VERSION, ResidentBinding, register_resident_provider,
)

def matches(model):
    return (
        tuple(model.components) == ("physical",)
        and type(model.components["physical"]) is NEPForceModel
        and model.weights["physical"] == 1.0
        and not model.retain_component_energy
    )


def configuration_key(model):
    return id(model.components["physical"]), tuple(model.weights.items())


def build_binding(evaluator, model):
    return ResidentBinding(ForceEvaluator.from_model(model.components["physical"]))


def trusted_hook(hook):
    return False  # This physical-only binding accepts an empty hook list.


def make_evaluator(physical):
    if RESIDENT_API_VERSION == 1:
        register_resident_provider(
            LinearCombinationForceModel, matches=matches, binding=build_binding,
            key=configuration_key, hook_type=SimulationHook, trusted_hook=trusted_hook,
        )
    return ForceEvaluator.from_model(LinearCombinationForceModel({"physical": physical}))
```

#### Selection and fallback

`matches(provider)` accepts the supported instance configuration. For a composition,
check the exact component types and identities, weights, force semantics and any other
conditions needed for equivalence. PyDyn checks original methods and properties on its
built-in composition and physical NEP methods. The adapter checks the semantics of
classes owned by its package. Several packages can register against the same provider
class. PyDyn selects a public adapter only when exactly one predicate matches, and preserves
embedded ownership of its legacy layouts. A subclass must register its own adapter.
Repeating a registration with the same callback objects is idempotent. Reusing the
same predicate with a different factory, key or hook contract raises `ValueError`.
`key(provider)` returns an immutable, equality-safe snapshot of the selected
component identities, method identities and configuration. Keep evolving trajectory data out
of this key. Prepared signatures freeze the registrations and keys used by their routes.
A plan stays valid when an unrelated provider registers. Changes affecting its own
configuration require another `prepare()`.

`build_binding(evaluator, provider)` returns a `ResidentBinding` for the single
provider of an ordinary `ForceEvaluator` and `ForceRegistry`. The result supplies
`base`, an ordinary evaluator for the physical NEP model alone, and `hooks`, the
same hook objects supplied to the simulation in the same order. `trusted_hook(hook)`
checks the supported configuration and original methods of the exact registered
hook class. Keep the factory and eligibility probes pure, since preparation and
later checks can call them more than once. `unsupported(sim)` can return a fallback reason.
`check_neighbor_service(service)` and `neighbor_parameters(service)` provide the checked
shared-neighbor contract. A checked force query after restoration can lazily create the
shared service's Python master under its default rebuild schedule, and the resident plan
remains valid. A change to the effective rebuild schedule invalidates the plan. External
configurations without a usable, unambiguous registration keep Python force and lifecycle
calls, using hybrid numerical nodes when available. The embedded adapter continues to
route its rejected layouts through the legacy prepared path.

#### Static model and completed-step lifecycle

An optional bias binding implements the existing static `pairs_v1` ABI. Set `artifact` to the
original TorchScript bytes, `history` to the model's CUDA tensor-state mapping, and `cv_size`
to its positive CV dimension. The native program fills `positions`, `cell` and dynamic `side_array`
with center and neighbor columns. It
validates `cv_now`, scalar `bias`, `(N, 3)` `forces` and 9-component `virial` as finite FP64
outputs on the resident device. The virial order is `xx, yy, zz, xy, xz, yz, yx, zx, zy`.
The static model must keep its trajectory state explicit in the supplied inputs. `key()` freezes
bound configuration and `model_signature()` tracks the full serialized model.
`validate(execution)` checks live integration invariants. An empty artifact and a zero CV
dimension select physical-only NEP. Models that deposit history, use a different input or
output ABI, or rely on per-step Python hooks require their checked route.

The execution argument exposes `sim` for the live simulation and `service` for its checked
shared-neighbor service. During `publish(execution)`, `committed_step` gives the completed
step number, and `committed_values()` returns independent copies of the resident model's
output tensors on the caller's Torch stream for the resident device. The host clears stale
Python force caches before publication. Publish independently owned history and public
results before observers and write logs when the positive `log_interval` is due.

`publish_boundary(execution)` checks the adapter's exact geometry snapshot after a public
boundary. If coordinates or cell changed, call `execution.refresh_at_current_step()`.
PyDyn validates the plan, orders native and caller streams, accounts for work through
`record_calls`, and calls `publish` for the current step without advancing simulation time
or committing another history record. A failed native refresh locks the trajectory until
fresh restoration.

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
propagate to every unique child, including zero-weight ones. An optional
integration qualifies an exact composition through its adapter. Other
compositions use checked execution. ForceEvaluator helper identities
participate in prepared execution signatures.

### CUDA graph capture and cyclic resources

Python graph submission temporarily defers automatic cyclic GC. Reclaiming an
unrelated old CuPy allocation during capture can invalidate that CUDA graph.
The guard terminates capture on a body failure and restores the caller's GC
setting after capture, including begin/end failures. Warm-up, numerical
operations and ownership of captured temporaries remain unchanged.


## Force ownership and optional component restart

Components expose the pure optional `force_evaluators()` ownership query;
explicit empty ownership differs from a missing declaration. A legacy
`force_evaluator` attribute remains a compatibility source. The dynamics driver
collects actual operator routes and declared ensemble/hook/updater owners by
identity and does not inspect updater internals. Initialization validates each
operator's requested properties through its own route. Prepared signatures
freeze ownership method identity and routing, including opaque callback owners.
`SimulationHook` supplies stateless lifecycle defaults without optional imports.

`pygas.pydyn.PyGASForceModel` is an additive force model and a lifecycle hook.
The bias cache key tracks the force-packet generation. The last completed packet
precedes deposition and remains valid for the next first kick. Geometry
notification advances that generation even for stationary coordinates. Full
invalidation clears published results and lets the provider republish the same
owned packet. In a hybrid plan the standalone provider uses checked Python
evaluation. The static resident adapter publishes its native full-step packet
through the same force and checkpoint contracts.

StatefulComponent is an optional paired-method protocol. `pydyn.checkpoint`
collects stable component slots/aliases and independently owned portable values,
with no Torch or bias imports. Components own their configuration/shape checks.
NHC/MTTK preserve every array, dummy endpoint and reference field. Component
layout and clock are checked before dispatching any loader; partial failure
requires fresh restoration. No process IDs, CUDA pointers or execution plans
enter payloads. CheckpointWriter's opt-in companion publishes immutable files
before an atomic manifest, uses `allow_pickle=False`, and verifies both frame
and state hashes. The companion supplements an atomic frame. Standalone
`pygas.pydyn.load_checkpoint` restores complete biased MD into a fresh configured
simulation and checks the composition routes and weights.

Prepared routes remain frozen. Execute error hooks at the checked failure boundary
and include their method identity in prepared signatures.


### External GaN bias checks and timing scope

With standalone pyGAS installed, run `tests/gpu_checks/sampling/nep_parity.py`
with explicit `--model`, `--library`, `--gpumd` and `--output` paths.
It uses the standalone pyGAS workflow script to generate the GPUMD input and exports matching
TorchScript/AOTI artifacts, checks actual GPU-Sampling E/F/virial and all three
CV-log columns, and verifies exact PyDyn continuation. Six-significant-digit
legacy log precision is reported separately from packet accuracy.

Reuse its passed input directory with `tests/gpu_checks/sampling/lammps_parity.py`
(`--inputs`, `--model`, `--library`, `--lammps`, `--output`, optional
`--plumed-kernel`). Supply `--metal-pressure-factor` from the matching LAMMPS
`force->nktv2p` constant. Do not substitute a newer physical conversion constant
when reconstructing that executable's virial. The explicit PLUMED pair graph
must match the complete MIC-cutoff graph at every frame. Bias energy is taken
from same-frame PLUMED COLVAR; raw thermo timing is independently checked and
reported, including versions that call `getBias` before `performCalc`.

`tools/benchmark_native_execution.py` records actual execution coverage and separates
initialization, preparation, warmup and uninstrumented steady MD. Compare at
least five alternating fresh-process pairs with identical initial arrays,
potentials, original artifact and toolchain; verify final state and actual
execution coverage. Report idle-GPU controls, median and run-average P95.
Allocator figures exclude native NEP allocations and are not total peak memory.
These short engineering fixtures do not establish convergence or throughput
for larger production systems.

Portable WSL tools use caller-selected environments and derive site-packages from
the active Python version. Record the installed PyDyn and pyGAS revisions in
validation reports.

## Fixed nominal spin field contracts

`InterfacialDMIForceModel` uses explicit oriented half image bonds and the linear
off-sphere continuation s=m/nominal_mu. Exact cache dependencies include geometry,
vector, nominal moment/inverse and all owned bond/normal/D/mask parameters. Public
calls validate before cache lookup; failed calls clear the packet. Polar normals
and axial spins/D/fields preserve O(3), including reflections.

`EagerSOCMiaoForceModel` owns a frozen model. It deep-copies a caller-provided
module or loads a trusted `model_file` from the same byte buffer it hashes for
checkpoint identity. It enables autograd on a fresh leaf raw-moment tensor for
every call, even under caller no_grad/inference mode. Never reuse dictionaries containing HOTPP's derived mi/si/geometry features
or consumed graphs. Preserve the original model's internal feature definitions.
Use full raw `magnetic_forces_p`, publish owned FP64 output arrays, and multiply
by the fixed nominal moment exactly once for SPIN_TORQUES. Unknown neighbor
providers must declare full/cutoff semantics and retain complete packet checks.
Filter validated edges at the strict model cutoff using current FP64 coordinates
and Cartesian image offsets. Preserve edge order and distinct periodic images.
Result caching is disabled. The neighbor provider retains responsibility for
topology safety.

`MiaoForceModel(..., spin=True)` disables TorchScript JIT optimization for
each model call. Direction and geometry requests share spin features with
`magnetic_forces`. An optimized warmup can specialize the spin norm without
the radial derivative needed by a later `magnetic_forces` request. The scoped
setting is restored when the call exits.

SIB retains two field calls and an independent predictor. `SpinExtension.copy()`
copies vector, magnitude and inverse independently, preserving nonunit midpoint
vectors and exact nominal moments. Subclass constructors receive `spins=` with
the current magnetic moments before the arrays are copied. Markers retain
geometry with zero nominal moments/directions. These field providers do not add
atomic force or virial routes.

Tests: `tests/test_interfacial_dmi.py` and isolated real-Torch
`python -m pytest tests/gpu_checks/spin_fields --confcutdir=tests/gpu_checks/spin_fields -q`.
The regular suite invokes the latter in a subprocess. Tests cover full gradients,
raw-moment finite differences, radial fields, nominal scaling, timestep refinement,
O(3), permutation, input/graph/instance ownership, cache changes and zero markers.
The optional real HOTPP tests use identical weights with independent ASE neighbors
and FP64 evaluation. `tools.validate_spin_fields` accepts external loaded models
and full ASE labels, records explicit Tesla conversion, separates fitting error
from adapter parity, and bounds dynamics to at most eight validation steps.

### Complete driver checkpoint format

Callback state uses the same paired export/import contract. Validate the ordered
relative registration order and cadence of stateful callbacks and load each
object once. Restored drivers reserve a segment for each distinct output writer
before opening it, including writers added through the observer list or wrapped
by `attach()`. Closing and reopening a writer reuses its segment. FIRE initializes
observers before restoring their state and reuses them on the first run. Plain functions
may use external output sinks. A function with hidden integration history needs
a checkpointable component to own that history.

[中文](developer_manual_zh.md#完整驱动器检查点格式)

`Simulation`, `MonteCarlo` and `Minimization` share the complete checkpoint
entry points through `pydyn._driver_checkpoint.CheckpointDriver`. The NPZ schema
contains typed JSON metadata, units, the driver kind, global completed-step or
sweep count, the scientific configuration, complete core State arrays and
driver-specific progress. Deserialize with `allow_pickle=False`. Paths to model
weights and executable classes are resolved only by the caller's configured
objects. Output configuration and requested run length are independent of the
scientific signature.

Compare scalar temperatures and real-valued FIRE controls by exact numerical
value across Python and NumPy scalar representations. Arrays retain their dtype
and integral controls and Boolean flags retain their types.

Checkpoint publication writes a temporary file in the destination directory,
closes it and replaces the destination with `os.replace`. Scheduled saves run
at complete boundaries after lifecycle callbacks and observer dispatch. They
use the global counter, including after restoration and across successive
`run()` calls. The MD driver bounds scheduled runs at the next save step so
native and prepared execution can publish the same boundary. Restore validates
schema, units, driver kind, scientific configuration and core layout before
applying state. The MD adapter validates the clock, operator coefficients and
component slots/aliases, builds missing built-in chain templates independently
and restores the registered objects in place. Once mutation begins, failure
locks the driver and a new configured instance is required.

Force signatures describe configuration and property routes. Exact built-in
provider methods or explicit `checkpoint_identity()` methods supply portable data
with string keys, scalars, lists and numeric or Boolean NumPy arrays. Custom
providers must identify their force-defining configuration. Subclasses declare
their own identity. Compositions include ordered component names and weights.
On-disk NEP and HotPP adapters hash the bytes consumed by their loader.
DPA4C uses the adapter’s artifact hash and execution identity. In-memory eager
modules declare forward configuration and identify each
parameter and buffer by shape, dtype and content hash. Force caches, neighbor capacity and
backend evaluation counters stay transient. Explicit live-state adapters supply
paired `state_dict(state, conditions)` and
`load_state_dict(payload, state, conditions)` where needed, including committed
bias packets whose next use has scientific consequences.
During the configuration traversal, capture the physical providers reached
through registries and composite models. Store shared provider history once
and check its route slots before loading. Models registered as bias hooks keep
their existing component payload. Files with additional physical-model history
use v2 so older readers reject them. Runs whose state is fully represented by
v1 continue to use v1.

Built-in driver progress includes the MD time, extension and component histories,
SIB noise streams, MC sampler attempt stream and counters, and FIRE
velocity, mixing and positive-power history. Saved CUDA generator states require
the same CuPy version and generator layout. Custom stochastic components
must provide portable state for the random streams they own. Fresh restoration
skips startup initialization. Prepared plans, native graph pointers and runtime
handles are recreated through the normal execution API. Observer segment names
are reserved only after successful science-state restoration. Built-in file
writers use exclusive sibling reservations. A custom
observer or hook can supply `start_output_segment()` to participate.

#### Extending checkpoint support

`pydyn.checkpoint.read_checkpoint_frame()` reads only the shared atomic frame
and step from a v1 or v2 driver checkpoint. Keep this analysis path NumPy-only,
with ASE imported on conversion. New ensembles using the same core `State`
automatically expose their atomic frame through this reader.

For exact continuation under `Simulation`, reuse the MD adapter and existing
operator contracts. A new custom ensemble or operator declares its scientific
parameters with `checkpoint_config()`. Components with no history declare
`checkpoint_stateless = True`. Components owning history, including random
streams, implement `state_dict(state, conditions)` and
`load_state_dict(payload, state, conditions)`. Register required state
extensions on the fresh driver, or extend the adapter's restore-time layout
preparation if the driver normally creates them during initialization.

A new driver with its own step semantics can reuse `CheckpointDriver` and the
NPZ format. Its `_checkpoint_adapter()` supplies `configuration`, `collect`
and `restore` for the driver's settings and progress. Publish checkpoints at
successful, complete steps after callbacks and pending force checks. Compare
the first continued step with a continuous run in a fresh-process restart test.

### HotPP resident execution

Run `python -m tests.gpu_checks.hotpp_without_native` to exercise ordinary
replay, diagnostics and restart with imports of `hotpp.native_cuda` blocked.
Run `python -m pytest tests/gpu_checks/sampling/native_cuda_hotpp.py --confcutdir=tests/gpu_checks/sampling`
explicitly for optional Native CUDA plus standalone pyGAS coverage.

`compensated=True` is opt-in for flash, fused and native_cuda. Forward the
keyword only when enabled so older HotPP versions still load. The runtime
signature freezes the flag. Preserve the original physical ID and checkpoint
keys when disabled. A missing checkpoint key means compensation was off.
The native_cuda radial mode is either direct evaluation (`False`) or
interpolation (`"inline"`). Both checked and private replay owners must
match the configured mode. Restore rejects a change in either direction.

The optional LibTorch device module advertises `hotpp_replay_abi = 1`.
Only the original OptimizedMiaoForceModel with a matching full shared view,
staged short-range FP32 inference, distributed padding and a graph exposing
`raw_cuda_graph_exec()` can use the direct replay path. For native_cuda,
`fresh_native()` supplies an independent executable owner sharing frozen
weights. The private runtime must keep its original handle and buffer
addresses for the life of the plan. Validate them before launching each
chunk. Torch graph backends use a private runtime shell. Each runtime
captures using independent geometry and retains the original HotPP
model, its input tensors, outputs and executable separately from the checked
provider's graph. C++ holds the replay owner and waits for the last replay
event before releasing it. An observer may use the checked graph independently.

Native CUDA coordinates and image offsets must match the captured geometry
dtype. Legacy buffers use FP32. FP64 requires `hotpp_geometry64_abi = 1` and
matching pack kernels in both bridge and ordinary replay. Keep displacement
inputs in FP64 until the model performs the subtraction. Run
`tests/gpu_checks/installed_hotpp.py` with `python -I` against installed
wheels outside the checkout. Check Native CUDA on all supported targets,
and compiled Flash only for SM80 and newer. Run `bash tests/hotpp_install.sh`
to check the selection matrix without GPU access. Cross-compilation alone
does not establish runtime compatibility.

The native neighbor service computes current FP64 integer-image distances,
compacts strict-cutoff edges in candidate order, and normally reads back their count.
The optional `hotpp_native_bridge_abi = 1` groups output and state checks on
plain native_cuda runs. It still verifies finite values, positive masses and
exact geometry at the original boundaries. When the current candidate count
fits the graph, each 0/1 mask entry contributes at most one edge, so the pack
kernel can read the prefix total on device. Otherwise read and check the total
before writing any graph input. `hotpp_count_readbacks` counts successful
stages using this host check. Sampling retains the original interface.

The independent `hotpp_cell_cache_abi = 1` tracks `hotpp_cell_hits` and
`hotpp_cell_refreshes`. Each force update checks all positions and cell entries
for finiteness and compares all nine FP64 cell entries with an owned copy of
the last host-validated box. Only a complete match reuses the host cell,
inverse, heights and device inverse. Any change runs the original determinant,
conditioning and inverse checks. Always evaluate Verlet expiry with respect
to the last neighbor rebuild, which can predate the cached box.
Every unused edge is a legal self-loop beyond the cutoff. Reject overflow before
writing graph inputs. A failed chunk requires fresh restoration. The loop copies
the energy, force and required virial into trajectory-owned FP64 storage before
adding the optional bias. Numeric validation and neighbor status still require
host reads. Report actual `hotpp_replays` separately from integrator graph counts.
Only model content and inference choices participate in restart identity.
A replacement plan may reserve more directed edges.

Run `python -m pytest tests/gpu_checks/hotpp_resident.py --confcutdir=tests/gpu_checks -q`
in a CUDA environment with the matching HotPP source, standalone pyGAS and
native PyDyn modules. This uses generated engineering weights and independent
ASE neighbors with FP64 model evaluation.
