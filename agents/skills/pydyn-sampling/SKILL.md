---
name: pydyn-sampling
description: Run native PyDyn biased MD with the pyGAS plugin and existing Python procedures or .pt/.pt2 models. Use for NEP plus CV-only, static, MetaD, WTMetaD or OPES simulations and paired restarts.
---

# Native PyDyn sampling

Use this route for PyDyn execution. Start model construction, export, offline
analysis and GPUMD preparation with the `pygas-workflow` skill from pyGAS. For
native GPUMD deployment, follow the GPU-Sampling toolchain skill.

Read the sampling sections of `docs/user_manual.md` and `docs/developer_manual.md`.
Install the matching pyGAS checkout or wheel first, then install this branch
with the `sampling` and matching CUDA extras. Follow the paired
[installation instructions](../../../README.md#prerequisites).
Use `pygas.base` for CVs and algorithms, `pygas.runtime` for configuration, and
`pygas.integrations.pydyn` for the engine plugin. Existing `pydyn.sampling` imports
resolve to these same objects.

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
   authorize multiple sampling runtimes or changing the force composition.
3. Wrap the physical `ForceEvaluator` in `BiasedForceEvaluator`, give every
   force consumer that evaluator, and pass the same bias in `hooks=[bias]`.
   Bias augments physical E/F/virial; it must not replace the physical provider.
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
pyGAS analysis skills with this log convention. GPUMD-only recovery from a
CV log must not silently be applied to native PyDyn logs.

For AOTI, read the manifest and enforce exact toolchain/device/range checks.
Never silently fall back after a `.pt2` loading failure. Validate saved `.pt2`
against `.pt`, native reference, and actual MD/restart behavior. Standalone
loader success alone does not establish native integration or convergence.

Real Torch tests must run independently of the main suite's Torch mocks:
`python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q`.
The regular suite also invokes these in a subprocess. Run the scientific and
export regression suite from the pyGAS checkout in the same Torch environment.
