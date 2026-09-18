---
name: pygas-build-cv-model
description: Build and test pyGAS `CVOnlyProcedure` models as compatible `.pt` and optional `.pt2` artifacts. Use for zero-bias GPUMD observation, offline structure/per-atom CV evaluation, or separation from bias and monitor ABIs.
---

# Build a pyGAS CV-Only Model

## Dual artifact build

Workflow v1 continues to save only `.pt`. Workflow v2 uses `export_model_bundle(..., route="cvonly")`; keep the same six ordered Bias/CVOnly inputs and four outputs even though history is unused. Test empty history and empty/one-edge neighbor lists. Keep `.pt2` with its manifest and compare it to the unchanged TorchScript artifact.

Read [references/cvonly-contract.md](references/cvonly-contract.md), then adapt `assets/build_cvonly_cn.py`.

## Declare output metadata

For every output declare component name, level (`structure` or `atom`), shape, unit, reducer, atom group/order, neighbor cutoff, and periodic convention. Do not infer level only from a length-`N` vector.

## Build and close

1. Subclass `CVOnlyProcedure` and implement `_cal_cv(pos, cell, side_array)`.
2. Return a tensor with stable shape for every frame. Set `cv_dim` to total flattened values expected by validation/history allocation.
3. Register all persistent indices, types, references, and scales as buffers.
4. Script, save, reload, and validate with `$pygas-check-gpumd-contract --mode cvonly`.
5. Use `$pygas-analyze-trajectory` with explicit `--attach` for trajectory annotation.

For GPUMD logging, package the model through `GASMD`; it returns zero scalar bias, zero `(N,3)` forces, and zero nine-value virial. Do not use it with `PathSampling` or `FFSampling`, which require `status` and `commitor`.

Return the build script, `.pt`, output manifest, cutoff, units, validation result, and annotated trajectory command.
