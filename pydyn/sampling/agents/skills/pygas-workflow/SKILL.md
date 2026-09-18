---
name: pygas-workflow
description: Route complete pyGAS workflows across CV design, dual TorchScript/AOTInductor artifacts, MetaD, OPES, monitors, GPU-Sampling, trajectory analysis, and reweighting. Use for broad or mixed requests when the specialized route is unclear.
---

# Route pyGAS Workflows

## Artifact policy

Workflow v1 remains TorchScript-only and keeps its existing `.pt` behavior. New v2 work defaults to `artifact_formats: [torchscript, aoti]`: `export_model_bundle` adds `.pt2` and a manifest without changing the legacy dictionary ABI. A `.pt2` is a Linux/CUDA deployment binary; require exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, compute capability, dtype, dimensions, and declared ranges. Never silently fall back after an AOTI validation error. Keep the sibling `.pt` as the portable compatibility artifact.

Keep every workflow reproducible from source structure and static Python build script through TorchScript validation and downstream output. Read [references/workflow-map.md](references/workflow-map.md) before choosing a route.

## Establish scope

1. Resolve the pyGAS repository root from `pydyn/sampling/`, `agents/skills/`, and `pyproject.toml`.
2. Preserve the user's branch and unrelated changes. Keep portable project skills under `agents/skills`; never install or copy them globally unless explicitly asked. Create calculation artifacts with `$pygas-manage-workspace` under gitignored `workspace/<task>/`.
3. Treat the sibling GPUMD `GPU-Sampling-dev` branch as a read-only interface reference unless the user explicitly asks to change it.
4. Record the structure or trajectory path, atom order, units, PBC/cell, neighbor cutoff, CV formula and reduction, requested device/dtype, and desired artifact paths.
5. When a user designs the calculation in the visual workflow editor, treat `workspace/<task>/workflow.yaml` as the canonical editable graph and `workflow.md` as its human/agent-readable rendering. After any YAML change, reload/regenerate the graph build script; do not patch generated Python and assume the graph remains in sync.

## Native PyDyn execution

For native PyDyn CV testing, biased MD or restart, follow the sibling
`pydyn-sampling` skill. Python models need no manual export; GAScfg/run.in
closure below applies to GPUMD deployment, not native execution. The bundled
algorithms and the model/analysis skills remain shared across both engines.

## Select the route

- Build MetaD, WTMetaD, walls, or umbrella bias: use `$pygas-build-bias-model`, then `$pygas-check-gpumd-contract`.
- Build PLUMED-style OPES_METAD, OPES_METAD_EXPLORE, or OPES flooding: use `$pygas-opes`, then `$pygas-check-gpumd-contract --mode opes`.
- Build a zero-bias CV-only model for offline analysis or GPUMD CV logging: use `$pygas-build-cv-model`, then `$pygas-check-gpumd-contract`.
- Build a path-sampling or forward-flux stopping model: use `$pygas-build-monitor-model`, then `$pygas-check-gpumd-contract`.
- Compute CVs for an existing trajectory and attach them to structures or atoms: use `$pygas-analyze-trajectory`; first use `$pygas-build-cv-model` when no compatible `.pt` exists.
- Reconstruct WTMetaD rbias or a free-energy surface: use `$pygas-reweight-metad`.
- Reweight OPES or analyze flooding first-passage data: use `$pygas-opes` and the `pydyn-sampling opes-reweight` / `pydyn-sampling opes-flooding` commands.
- For a full simulation handoff, execute the build route, contract route, and relevant analysis route in that order.

## Enforce closure

Do not stop at generated source. Require all applicable checks:

1. Instantiate and `torch.jit.script` the model; never use tracing for data-dependent CV logic.
2. Save and reload the `.pt`, then run the reloaded model on a representative structure with a real cutoff neighbor list.
3. Check finite values, exact output keys and shapes, `cv_size`, atom count, float64 GPUMD inputs, and scalar bias/status semantics.
4. Compare at least one CV against an independently understandable structure or limiting case.
5. Generate or audit `GAScfg.yaml` and the `run.in` sampling line against the deployed GPU-Sampling interface.
6. Return the build script, `.pt`, config, validation result, analysis outputs, commands, task workspace location, and explicit scientific assumptions.

Never invent a CV reducer, atom group, unit conversion, periodic wrap, phase boundary, or umbrella convention silently. Make a reversible default only when it does not change the scientific meaning; otherwise request the missing definition.
