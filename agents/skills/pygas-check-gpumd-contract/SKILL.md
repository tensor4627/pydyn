---
name: pygas-check-gpumd-contract
description: Validate pyGAS `.pt`, `.pt2`, or manifest artifacts against GPU-Sampling ABIs and generate safe `GAScfg.yaml` plus `run.in` snippets. Use for schema, dtype, shape, capacity, toolchain, route, neighbor, or deployment checks.
---

# Check the pyGAS-GPUMD Contract

## Artifact formats

Accept `.pt`, `.pt2`, or `GASCVModel.manifest.json`. For `.pt2`, require the sibling manifest and verify artifact hash, ordered names, PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, compute capability, atom/CV dimensions, and history/neighbor/OPES capacities. Any mismatch is a hard error, not a fallback. Validate `.pt` separately to preserve its established cross-CUDA behavior, then compare eager, `.pt`, Python `.pt2`, and independent C++ `.pt2` outputs.

Read [references/gpumd-contract.md](references/gpumd-contract.md). Validate the serialized artifact that GPUMD will actually load, not only the Python module before saving.

## Validate a model

Run `scripts/validate_model.py MODEL.pt STRUCTURE --mode bias|cvonly|monitor|opes --cutoff RC --cv-size D [--kernel-capacity K]`. Pass the mode explicitly: `bias` for `MetaDProcedure`/`WTMetaDProcedure`, `cvonly` for `CVOnlyProcedure`, `monitor` for `TorchPathSampling`, and `opes` for `OPESProcedure`. `auto` safely detects monitor output, but bias and CV-only intentionally share the GASMD ABI and cannot be distinguished from one forward result.

Require successful load and forward execution; finite tensors; exact required keys; scalar bias or status; matching `cv_size`; `(N,3)` forces and nine virial values for bias/CV-only/OPES; and one-dimensional `commitor` for monitor. OPES validation must also initialize the requested kernel capacity and verify every exact-state tensor and metadata field. A CV-only model can use the `GASMD` route with zero bias, but it is not a path/FFS monitor.

## Generate configuration

Run `scripts/write_gascfg.py STRUCTURE GAScfg.yaml --mode bias|cvonly|path|ffs|opes --cv-size D --neighbor-rc RC --max-neighbors K`. Choose `K` from a measured safety margin, not atom count folklore. For OPES, also audit kernel capacity, paired state/restart intervals, and flooding stop settings. Never use zero intervals.

Audit the generated config and emit the matching `run.in` line. Warn that the current C++ monitor has known `target_stage`, overload-routing, duplicate-terminal-log, small-cell duplicate-neighbor, and neighbor-capacity risks.

Return the validation JSON, config, run line, exact source model/structure, and all warnings that still need a real GPU-Sampling smoke test.
