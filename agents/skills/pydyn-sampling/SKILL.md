---
name: pydyn-sampling
description: Run PyDyn biased MD with standalone pyGAS Python models, TorchScript or AOTI. Use for CV-only, static, MetaD, WTMetaD or OPES simulations and full-step restarts.
---

# PyDyn sampling with standalone pyGAS

Use this route for PyDyn execution. Use `pygas-workflow` from the standalone
pyGAS project for model construction, analysis and GPUMD deployment.

## Install

Use the same Python 3.10+ CUDA environment for both packages. For ordinary
sampling, install the matching PyDyn CUDA extra, for example
`python -m pip install -e ".[cuda12]"`, then install a standalone pyGAS wheel
or source checkout. For resident sampling, build the PyDyn wheel with
`PYDYN_WITH_TORCH=ON`, the target `CUDA_ARCHES` and `--no-build-isolation`.
Install both native extensions through that wheel, a NEP candidate ABI v1
library and a pyGAS build with the resident adapter. Record the package
revisions and native library for an auditable handoff.

[User installation guide](../../../docs/user_manual.md#native-pygas-sampling) · [Developer contract](../../../docs/developer_manual.md#standalone-pygas-integration)

## Assemble and select the execution path

Import CV definitions and bias algorithms from `pygas.base`, `SamplingConfig`
from `pygas.runtime` and the provider and checkpoint functions from `pygas.pydyn`.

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
   use `ForceEvaluator.from_model`. Register the same bias objects once each in
   `hooks`. Every force consumer must route through the registered biases.
4. Use standard NVE, NHC/Berendsen NVT or MTTK NPT. Geometry must be CUDA FP64,
   fully periodic and right-handed, with cell heights strictly above twice the
   bias cutoff. The optimized Verlet, spin, embedded MC and arbitrary geometry
   constraints are not supported by this bridge.
5. For resident execution, use one built-in NEP or an eligible short-range
   OptimizedMiaoForceModel with HotPP replay ABI 1 and energy, forces and
   virial enabled. Combine it with one static dynamic
   `pairs_v1` TorchScript bias, each at weight `1.0`, with checked views of the
   same shared service. The bias is the sole hook. Pass an in-memory model
   for scripting or a saved TorchScript artifact. After `prepare(backend="device")`,
   inspect `execution_type`, `native_fragments` and `python_boundaries`. A
   resident report includes the configured native sampling fragment. Hybrid
   can contain native numerical nodes with checked Python forces, and fallback
   retains the Python/CuPy path. Check the actual report for your configuration.

For AOTI, read the manifest and enforce exact toolchain, device and range
checks. Treat a selected `.pt2` loading failure as an error. Check the selected
artifact against its model reference and verify MD and restart behavior.

## Logs and restart

Due sampling logs precede callbacks at each committed step. In the resident
path a geometry edit returned by a callback refreshes the force packet for the
same step. The original log row and sampling revision are preserved.

Call `save_checkpoint(sim, path, physical_id=...)` after a complete step. Use
`load_checkpoint(fresh_sim, path, physical_id=...)` with matching potential
identity and composition. Instantiate fresh objects with `initializer=[]` and
a fresh log directory before loading. Prepare again to resume in device mode.
Alternatively, compatible hosts and providers with checkpoint identity methods
support sim.save_checkpoint(path) and fresh_sim.restore_checkpoint(path) before
preparation. Keep these formats separate. Validate split runs against
uninterrupted execution, including sampling and chain state.

Keep calculations under ignored `workspace/<task>/`. `GASCVsteps.txt` maps log
rows to full MD steps. Convert to time with the explicit `dt` in ps. Use the
analysis skills from standalone pyGAS with this PyDyn log convention.

## Validate

Run the joint regressions on real CUDA outside the main suite's Torch mocks.

```bash
python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q
```

Run model, runtime and export regressions in the standalone pyGAS checkout.
