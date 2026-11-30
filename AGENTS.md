# Repository Instructions

## Repository hygiene and documentation

- Keep only portable project skills in the repository; personal environment setup skills and machine-specific paths stay outside the project.

- Keep generated output, logs, model weights/checkpoints, private-model artifacts, and machine-specific validation evidence untracked.
- The entire `benchmarks/` tree and GPUMD's `neighbor.out` diagnostics are ignored; keep reusable validation code under `tests/` or `tools/`.
- Keep internal reports, handoffs, review notes, and planning artifacts untracked, including `docs/superpowers/`.
- Document user-facing behavior in the user manuals and implementation contracts in the developer manuals; consult relevant sections as needed. Separate maintained design documents require the project owner's explicit approval.
- Record confirmed, reusable repository conventions and design invariants in the relevant `AGENTS.md` within the same change; replace superseded rules and omit temporary discussion or proposals.

## Testing

- Real HotPP integration checks run as standalone scripts under
  `tests/gpu_checks/`: the shared pytest fixtures mock Torch. Compare identical
  weights and retain an independent ASE-neighbor/FP64 reference for E/F/virial.

- Keep reproducible tests under `tests/` for public behavior, scientific definitions, and meaningful regressions.
- During feature development and fixes, run only the tests needed to validate the affected behavior. Batch related edits before testing; do not run the full suite after each edit or rerun passing tests without relevant changes or new evidence.
- Before handing off a merge request containing code changes as ready for review, run the full suite once: `python -m pytest tests/ -q`. Fix failures caused by the change and rerun affected tests; repeat the full suite only when subsequent changes create broader regression risk.
- For documentation-only changes, check the content and diff without running code tests. Report actual test results and any environment blockers or skipped coverage in the merge request; do not describe an incomplete run as passing.

## Merge requests

- Agents may create branches, commits, pushes, and merge requests for requested work. Complete relevant verification and fixes, update the merge request, then hand off for review.
- Do not merge, enable automatic merging, or push directly to `main`; the project owner performs the merge.

## Force cache invariants

- NEPBatch owns one native engine for disconnected fixed-cell replicas. Keep
  every directed image edge inside its replica, independent neighbor safety
  checks and owned per-replica E/F/virial packets. Batch candidate ABI v1 uses
  per-row cells and exact original built-in neighbor methods. Retain rebuild
  bounds, producer lifetimes and fresh geometry checks. Overrides and older
  libraries use checked offset graphs. ParallelSimulation reuses existing
  NVE/NVT operators and the ordinary lifecycle. Require a distinct neighbor
  service for each replica and lock the group after partial execution failure.
  Report throughput from paired complete-step timings.

- Linear force composition owns weighted totals and unscaled component
  snapshots. Copy borrowed child arrays before evaluating the next one.
  Weight changes are atomic between completed steps, affect cache parameter
  keys and invalidate wrapper and child results. Forward fresh calls,
  invalidation and batch boundaries to every unique child.

- UFM pair parameters are immutable and explicit by unordered atomic-number
  pair. Include its optional energy shift in cache keys; shifting energy must
  not change force or virial. Preserve distinct image edges and full validation
  for unknown half-neighbor providers. Only exact built-in checked views may
  reuse current-geometry packet checks.

- The legacy `CudaNeighborList` extension launches on CUDA's default stream. Bridge nondefault CuPy streams before coordinate search and after output conversion.
- Candidate rows and images may persist until rebuild, while distances and exact geometry validity must be refreshed against current coordinates and cell. Native NEP applies its physical cutoffs to the whole candidate graph, including skin and larger shared requests. Preserve every image edge, row capacity and current-stream ownership.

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

- Optional execution integrations register immutable exact-class adapters from
  their own package. Core provider/hook probes must not import optional packages.
  Freeze registrations in prepared signatures; unknown overrides retain checked
  Python execution. Resident reference fallbacks preserve owned storage and
  consume acquired force packets once. Partial native/hybrid failures require
  fresh restoration; native counters advance only after commit validation.

- Prepared execution is explicit and instance-local. Freeze operator structure and routing, but keep numeric arrays and thermodynamic targets live. Revalidate at public run/direct-step entry and after opaque callbacks; preserve request scopes, operation order, geometry notifications, failure locking and checkpoint restoration without plans.
- Plain provider eligibility must work without importing the optional sampling or Torch stack. Native resident execution owns its buffers, warms up independent data, and reports resident, hybrid and fallback coverage separately. Unknown operators remain checked Python boundaries; graph submissions are not kernel counts or throughput evidence.

- Fused chain kernels preserve fourth-order weights, subloops, dummy endpoints,
  operator order and device-owned checkpoint state. Keep the reference recurrence
  for unsupported layouts and numerical regression; do not drop validation or
  replace integration substeps for speed. Honor the current CuPy stream.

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
