---
name: pygas-opes
description: Build, validate, run, restart, reweight, and compare PLUMED-style OPES as compatible `.pt` and fixed-capacity `.pt2` artifacts. Use for OPES modes, flooding, compressed state, exact checkpoints, diagnostics, or PLUMED audits.
---

# Build and validate pyGAS OPES

## Dual artifact and exact state

Workflow v2 exports OPES as a fixed-capacity, mask-driven tensor state transition. Exported branching and slicing must not use `.item()`; recursive merge uses tensor control flow, and capacity failure rolls back to the last consistent state. Generate the unchanged `.pt` plus `.pt2` and manifest. The AOTI ABI carries the same eight exact-state tensors and diagnostics as TorchScript.

Use the same `OPES_STATE.pt` schema for both backends. Prove `.pt -> checkpoint -> .pt2` continuation and the reverse direction; state tensors, deposition step, rollback flag, status, and restart step are exact-match fields. A `.pt2` toolchain mismatch is a hard error, never a fallback.

Use the independent OPES route for new work. Never present the legacy append-only OPESGaussianBias under GASMD or MetaD as equivalent to PLUMED.

Read references/opes-contract.md before building or validating a model. Also read references/plumed-validation.md for every PLUMED comparison or scientific equivalence claim.

## 1. Record scientific choices

Do not silently choose ordered CV definitions, atom groups or order, units, periodic bounds, temperature, barrier, bias factor, pace, fixed versus adaptive sigma, sigma minimum, compression threshold, kernel cutoff, recursive merging, neighbor cutoff or capacity, FES grid, or flooding basin and transition regions.

OPES energies are eV in pyGAS and GPU-Sampling. Convert PLUMED or LAMMPS energies explicitly. Select mode EXPLORE for OPES_METAD_EXPLORE; do not emulate it by editing METAD weights.

## 2. Build the model

Subclass OPESProcedure and implement _cal_cv(pos, cell, side_array) with a fixed ordered vector. Configure Settings.cv_size and OPES. Equal periodic_min and periodic_max values mean non-periodic. sigma: ADAPTIVE enables PLUMED-style adaptive width.

For flooding, override _cal_excluded_region, _cal_status, and _cal_committor. Unit-test transition and basin boundaries before runtime stopping.

Use assets/build_alanine_phi_psi_opes.py for the canonical 22-atom alanine phi or psi example. Its Python indices and matching one-based PLUMED indices are recorded in the generated manifest.

## 3. Save, reload, and validate

Save the build source next to the pt file, reload the saved model, call initialize_state(capacity), and run agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py with --mode opes, the representative structure, cutoff, CV size, and kernel capacity.

Require finite bias, forces, virial, and all v1 OPES state and diagnostic outputs. The validator crosses the first-update boundary; loading alone is insufficient.

## 4. Create the GPU-Sampling handoff

Use pygas-manage-workspace with --mode opes, or use agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py with --mode opes.

The run line must be OPES model.pt GAScfg.yaml [OPES_STATE.pt]. Never use GASMD or MetaD for the new implementation. Preserve OPES_COLVAR, OPES_KERNELS, and OPES_STATE.pt in results.

## 5. Prove runtime and restart behavior

Build the exact GPU-Sampling-dev revision with compatible CUDA and LibTorch. Run a CUDA smoke test, then split an identical deterministic job at a checkpoint. Compare uninterrupted and restarted state tensors, next-step bias, force, zed, neff, work, compressed-kernel count, and terminal step. Treat kernel-capacity exhaustion and neighbor overflow as hard failures.

Online MPI multiple walkers and PLUMED experimental kernel NLIST are not in the v1 ABI. Use independent replicas and aggregate offline; report this limitation.

## 6. Reweight and analyze flooding

Use pydyn-sampling opes-reweight OPES_COLVAR fes.yaml. Record temperature, CV columns, bins, bounds, periodicity, and extra-bias columns. Weight with exp(beta times total instantaneous bias); never use rct or zed as a time-dependent offset.

Use pydyn-sampling opes-flooding for acceleration factors and first-passage summaries. In `flooding.yaml`, `time_step` is the physical time per MD step, not the OPES log interval; integration follows the actual `step` column. Report successful and total trajectories, biased and unbiased first-passage times, acceleration factors, uncertainty, transition-region bias audit, and flooding-barrier validity.

## 7. Compare with PLUMED

First verify CV sign, periodic convention, atom order, and units on frozen structures. Then run a deterministic update-sequence test and a matched molecular test. For independent long trajectories compare reweighted FES coverage, ESS, aligned overlap RMSE and MAE, basin free-energy differences, probability divergence, block convergence, compressed-kernel growth, and timing. Framewise trajectory equality is not expected after chaotic dynamics.

Keep raw engine outputs in results, plots and tables in analysis, and all task-specific files inside workspace/task.
