# Repository Instructions

## Repository hygiene and documentation

- Keep generated output, logs, model weights/checkpoints, private-model artifacts, and machine-specific validation evidence untracked.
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

- Native NEP force arrays borrow engine storage; copy them before retaining
  historical results. Result invalidation must also clear its fixed-cell
  metadata binding. The backend uses the legacy default CUDA stream only.

- Distinguish unknown dependencies or mutations (`None`) from explicitly empty sets. Default force caching requires complete state/context dependencies and parameter keys, with exact input equality.
- Full result invalidation must reach every provider, including providers with no State dependencies. Cache snapshots must preserve container types and independently copy nested mutable inputs.
- Result invalidation must not replace independent neighbor-list safety checks. Optimized integrators must own saved forces and receive external state-mutation notifications.
- Property planning may expand requests only within explicitly declared read-before-write operators and provider input lifetimes; preserve operation order, time coefficients, and opaque predictor evaluations.

## Dynamics package boundaries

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
