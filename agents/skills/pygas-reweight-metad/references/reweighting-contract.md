# WTMetaD reweighting contract

## Artifact metadata

For `.pt`, reflect the serialized Gaussian module as before. For `.pt2` or manifest, select the named entry in `scientific.wtmetad_biases` and read sigma, height, scale, temperature, bias factor and periodic wrap; this path must not require loading CUDA code. Reject missing or ambiguous bias metadata. Record artifact/manifest hashes with the FES so later deployment rebuilds do not change its provenance.

## Accepted model

`WTMetaDReweighting.from_pt` searches scripted submodules for `sigma`, `weight`, `scale`, temperature, and bias factor. Periodic wrapping is recovered from `pdl` when present. Pass `bias_name` if multiple modules qualify.

## Files

- `GASGaussian.txt`: one hill per row, instantaneous bias first, followed by all CV components.
- `GASCVlog*.txt`: one observation per `cv_log_interval`, with bias, CV components, and mean bias force. It is not a hill file.
- `fes.yaml`: equal-length `grid_min`, `grid_max`, and `grid_bins`/`grid_num`; optional `rct_stride`, `cv_labels`, and `max_free_energy`.
- `GASrGaussian.txt`: bias, rct, rbias, logweight, then CV values.
- `GASFES.txt`: grid coordinates, free energy, probability, histogram.

## Method checks

Require `bias_factor > 1`, positive temperature, positive grid bins, increasing bounds, and matching dimensions. The grid point product is memory-critical. `rct_stride > 1` trades accuracy for speed.

Direct sum-hills uses `F = -gamma/(gamma-1) * V` and shifts its minimum. Reweighted histograms use rbias-derived weights. Compare only overlapping finite bins after independent minimum shifts; poor overlap is a sampling issue, not automatically a code defect.

## Recovering hills from GPUMD CV logs

Current `GPU-Sampling` evaluates the model, then at positive steps divisible by `cv_storage_interval` appends the current `bias/CV` to Gaussian history, and finally writes the regular CV log. Therefore, if `R = cv_storage_interval / cv_log_interval` is an integer and the file begins at step zero, recover hills from zero-based CV-log rows `R, 2R, 3R, ...`. The bias in each selected row is the bias before adding that row's hill.

Validate this phase instead of trusting filenames. For sampled hill index `i`, reconstruct its pre-deposition bias from prior centers:

`V_i = sum_{j<i} w exp[-bias_j/(kBT(gamma-1))] exp[-(s_i-s_j)^2/(2 sigma^2)]`.

Compare `V_i` with the selected row's recorded bias. Large structured residuals indicate a wrong phase, restart concatenation, a nonzero wall contribution, changed model parameters, or a truncated log.

Use the full known periodic or wall domain to calculate the time-dependent normalization `c(t)`; using only the observed window changes time-dependent weights. At a deposition row the regular CV log still represents the history before the new hill. Between depositions, map each log sample to the number of hills already active.

## Convergence claims

Report at least:

- 25/50/75/100% cumulative sum-hills curves on one fixed grid;
- the 75%-to-100% RMSE inside each trajectory's production support and across the full configured domain;
- production-block CV means/standard deviations, tail hill height, bias growth rate, and reweighting effective sample size;
- pairwise support intersection and distribution overlap for independent trajectories;
- history capacity usage from `max_cv_nums`.

Treat direct sum-hills outside sampled support as extrapolation even when it is smooth. Local stability does not establish ergodicity. Do not report relative basin free energies from replicas with disjoint support because their additive free-energy offsets are undetermined. If replicas are at different temperatures, pressures, Hamiltonians, or bias parameters, analyze them separately unless a valid ensemble-combination method is supplied.

## CLI

`pydyn-sampling reweight MODEL.pt fes.yaml` uses `./GASGaussian.txt`. To choose the hills file, use `pydyn-sampling reweight MODEL.pt GASGaussian.txt fes.yaml`. Output paths, device, bias name, and RCT stride have CLI overrides.
