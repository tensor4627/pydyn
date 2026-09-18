---
name: pygas-reweight-metad
description: Reconstruct WTMetaD rbias, FES, and convergence from pyGAS `.pt`, `.pt2`/manifest metadata, Gaussian histories, or CV logs. Use for reweighting, recovered hills, replica/time-block checks, periodic grids, or reconstruction comparisons.
---

# Reweight pyGAS WTMetaD

## Artifact formats

`pydyn-sampling reweight` and the convergence helper accept `.pt`, `.pt2`, or manifest. `.pt` keeps module reflection. `.pt2`/manifest reads recorded WTMetaD parameters and ordered CV metadata without executing the deployment package, so offline reweighting is not tied to a CUDA host.

Read [references/reweighting-contract.md](references/reweighting-contract.md). This route supports WT Gaussian modules that serialize `sigma`, `weight`, `scale`, temperature, and bias factor.

## Prepare inputs

Verify that each `GASGaussian.txt` row is `bias cv0 ... cvD`, that the chosen model contains one compatible WT bias module, and that grid vector lengths match `D`. Use `--bias-name` when several Gaussian modules match.

Distinguish `GASCVlog` from `GASGaussian`: CV logs contain `bias, CV..., mean_force` at `cv_log_interval`; Gaussian files contain one deposited hill per row at `cv_storage_interval`. Never pass an unsampled CV log directly to `pydyn-sampling reweight`.

Create `fes.yaml` with `grid_min`, `grid_max`, `grid_bins` (or `grid_num`), and optional `rct_stride`, `cv_labels`, and `max_free_energy`. Keep the grid product below the configured memory guard.

## Run and verify

Run `pydyn-sampling reweight MODEL.pt [GASGaussian.txt] fes.yaml`. Confirm creation of `GASrGaussian.txt`, `GASFES.txt`, and `FES.png`; inspect finite grid coverage and normalize comparisons by subtracting each surface minimum.

For scientific validation, use `WTMetaDReweighting.benchmark_reconstruction` to compare direct sum-hills and reweighted surfaces on an overlapping finite region. Report hill count, grid, stride, timing, overlap points, RMSE/MAE, periodic wrap handling, and sampling limitations.

## Recover CV logs and assess convergence

For one-dimensional GPUMD CV logs, run:

```text
python scripts/analyze_cvlog_convergence.py MODEL.pt GAScfg.yaml GASCVlog-*.txt --output-dir fes-analysis
```

The script reads the model temperature, bias factor, Gaussian width/height, and wall domain; recovers hills using GPUMD's storage-before-log ordering; validates the phase by reconstructing recorded node biases; and writes recovered Gaussian files, direct and reweighted curves, time-prefix metrics, replica-overlap metrics, plots, JSON, CSV, and a report.

Interpret local and global convergence separately. A small 75%-to-100% curve change inside a trajectory's sampled support proves only local shape stability. Require overlapping support, repeated transitions, and agreement of independent curves before claiming a global FES. Do not pool replicas from different thermodynamic states or disjoint CV supports merely to obtain a smooth curve.
