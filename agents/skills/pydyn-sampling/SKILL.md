---
name: pydyn-sampling
description: Design Python CVs and run native PyDyn biased MD with the bundled pyGAS main implementation, or deploy existing .pt/.pt2 models. Use for NEP plus CV-only, static, MetaD, WTMetaD or OPES simulations and paired restarts.
---

# Native PyDyn sampling

Use this route for PyDyn execution. Use `pygas-workflow` and
`gpumd-gpu-sampling-wsl` for GPUMD deployment; a GAScfg/run.in handoff does not
execute PyDyn. Both routes use the same pinned CV, bias and export implementation.

Read the sampling sections of `docs/user_manual.md` and
`docs/developer_manual.md`. The synchronized source is recorded in
`pydyn/bias/upstream.json`; only `tools/sync_pygas.py` should regenerate it.
Never import a sibling working tree or install the generic upstream `base` package
to make a native simulation work. Import `pydyn.bias.base` for CVs/algorithms
and `pydyn.bias` for the runtime/engine bridge.

Record atom order, CV formula and reduction, units, cutoff, PBC, capacities,
deposition pace, ensemble and timestep. Do not infer production parameters from
`examples/nep_sampling.py` or the two-atom engineering tests.

1. Build a Python procedure, or select a saved `.pt`, `.pt2` or bundle manifest.
   Python models are privately copied and scripted in memory. No manual export
   is needed. Test CV values and coordinate/strain derivatives independently.
2. Construct `SamplingConfig`, a bias neighbor list, and
   `PyGASForceModel(model_or_path, config, neighbors)` for each trajectory.
   Before execution, `SharedNeighborList.bind` can replace participating NEP,
   HotPP and bias lists with cutoff-specific views of one maximum-cutoff graph.
   Enforce each consumer's image/capacity contract directly or with a matching
   built-in checked view. Unknown providers retain full checks; sharing does not
   change force composition or weaken image/capacity checks.
3. Compose physical and bias providers in `LinearCombinationForceModel`, then
   use `ForceEvaluator.from_model`. Register each bias once in `hooks`; every
   force consumer must route through the registered biases. Arbitrary provider
   counts and finite signed weights are supported. `BiasedForceEvaluator` is a
   compatibility constructor for the same ordinary composition.
4. Use standard NVE, NHC/Berendsen NVT or MTTK NPT. Geometry must be CUDA FP64,
   fully periodic and right-handed, with cell heights strictly above twice the
   bias cutoff. The optimized Verlet, spin, embedded MC and arbitrary geometry
   constraints are not supported by this bridge.
5. Use `save_checkpoint`/`load_checkpoint` with the actual potential identity.
   Restart into fresh objects with `initializer=[]`; use a fresh log directory.
   Hills or MD-only checkpoints are not complete restarts. Check uninterrupted
   versus split runs, including sampling tensors and thermostat/barostat state.

Keep calculations under ignored `workspace/<task>/`. `GASCVsteps.txt` maps log
rows to full MD steps; convert to time with explicit `dt` in ps. Reuse the
bundled analysis skills with this log convention. GPUMD-only recovery from a
CV log must not silently be applied to native PyDyn logs.

For AOTI, read the manifest and enforce exact toolchain/device/range checks.
Never silently fall back after a `.pt2` loading failure. Validate saved `.pt2`
against `.pt`, native reference, and actual MD/restart behavior. Standalone
loader success alone does not establish native integration or convergence.

Real Torch tests must run independently of the main suite's Torch mocks:
`python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q`.
The regular suite also invokes these in a subprocess. Upstream regression tests:
`python -m pytest pydyn/bias/upstream_tests -q`.
