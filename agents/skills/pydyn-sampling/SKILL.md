---
name: pydyn-sampling
description: Run PyDyn biased MD with standalone pyGAS Python models, TorchScript or AOTI. Use for CV-only, static, MetaD, WTMetaD or OPES simulations and full-step restarts.
---

# Native PyDyn sampling

Use this route for PyDyn execution. Use `pygas-workflow` from the standalone
pyGAS project for model construction, analysis and GPUMD deployment.

Read the sampling sections of `docs/user_manual.md` and `docs/developer_manual.md`.
Use the same Python 3.10+ CUDA environment for both packages. From the PyDyn
checkout install the CUDA extra matching the environment, for example
`python -m pip install -e ".[cuda12]"`. Install the pyGAS 0.3.0 candidate wheel
or an equivalent source checkout with `python -m pip install /path/to/pygas`.
Import CVs and algorithms from `pygas.base`, `SamplingConfig` from `pygas.runtime`,
and the force provider and checkpoint functions from `pygas.pydyn`. Record which
candidate or source revision supplies those interfaces for a reproducible handoff.

Record atom order, CV formula and reduction, units, cutoff, PBC, capacities,
deposition pace, ensemble and timestep. Do not infer production parameters from
`examples/nep_sampling.py` or the two-atom engineering tests.

1. Build a Python procedure or select a saved `.pt`, `.pt2` or bundle manifest.
   Python models are privately copied to FP64 and scripted in memory by
   default. Pass `backend="eager"` to run a Python model directly. Test CV values
   and coordinate/strain derivatives independently.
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
   counts and finite signed weights are supported. The standalone provider
   uses the checked Python force and lifecycle interfaces. For `backend="device"`,
   read the preparation report for the native nodes and Python boundaries.
4. Use standard NVE, NHC/Berendsen NVT or MTTK NPT. Geometry must be CUDA FP64,
   fully periodic and right-handed, with cell heights strictly above twice the
   bias cutoff. The optimized Verlet, spin, embedded MC and arbitrary geometry
   constraints are not supported by this bridge.
5. Call `save_checkpoint(sim, path, physical_id=...)` after a complete step.
   Use `load_checkpoint(fresh_sim, path, physical_id=...)` with matching
   potential identity and composition. Instantiate fresh objects with
   `initializer=[]` and a fresh log directory before loading. Validate split
   runs against uninterrupted execution, including sampling and chain state.

Keep calculations under ignored `workspace/<task>/`. `GASCVsteps.txt` maps log
rows to full MD steps. Convert to time with the explicit `dt` in ps. Use the
analysis skills from standalone pyGAS with this PyDyn log convention.

For AOTI, read the manifest and enforce exact toolchain, device and range
checks. Treat a selected `.pt2` loading failure as an error. Validate the
selected artifact against the corresponding model reference and check its
actual MD and restart behavior.

Run the joint regressions on real CUDA outside the main suite's Torch mocks.

```bash
python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q
```

Run model, runtime and export regressions in the standalone pyGAS checkout.
