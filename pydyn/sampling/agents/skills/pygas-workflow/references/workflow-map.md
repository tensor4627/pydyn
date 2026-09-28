# pyGAS workflow map

## Workflow versions and deployment

- v1 is immutable TorchScript behavior: build/load `.pt`, dictionary ABI, and existing `run.in` stay unchanged.
- v2 may generate `.pt`, `.pt2`, and `GASCVModel.manifest.json` atomically. `deployment_backend` selects which artifact appears in the run line; it does not delete the sibling.
- CUDA 11.8 remains a supported TorchScript environment. PyTorch 2.13 has an official cu129 build but no cu118 build, so CUDA 12.9 is the primary AOTI stack. Other CUDA builds are allowed when Python and LibTorch match exactly.
- AOTI packages are not portable across PyTorch base version, CUDA major/minor, C++ ABI, device compute capability, or declared shape/capacity constraints.

## Shared invariants

- GPUMD `GPU-Sampling` supplies Cartesian positions in Angstrom, a row-vector `3 x 3` cell, a directed `M x 2` neighbor index tensor, and float64 CUDA tensors.
- The neighbor cutoff in `GAScfg.yaml` must cover every distance-dependent CV cutoff. Preserve atom order and chemical types used when the model was built.
- Bias models return `cv_now`, scalar `bias`, `N x 3` `forces`, and nine-component `virial`.
- Monitor models receive only `positions`, `cell`, and `side_array`; they return scalar integer-like `status` and one-dimensional `commitor`.
- `GASGaussian.txt` rows are `bias cv0 ... cvD`; `GASCVlog.txt` differs by route and must not be parsed by position without knowing the route.

## Route A: biased sampling

`structure + CV definition + bias parameters -> static build script -> .pt -> contract validation -> GAScfg.yaml + run.in -> GPUMD -> GASGaussian.txt/GASCVlog.txt -> reweighting`

Use `WTMetaDProcedure` when any selected bias consumes `bias_traj`. In the current Python API, ordinary Gaussian MetaD also exposes the three-argument bias signature, so generated models commonly use `WTMetaDProcedure` even though only WTMetaD uses the history bias values.

An umbrella centered at `c` is representable with `FlexibleWallBias` by setting `lb=ub=c`, `lk=uk=k`, zero steps, and zero growth. This yields `0.5*k*(s-c)^2` on either side; document that `k` follows CV units and energy in eV.

## Route B: path sampling and FFS

`structure + committor CV + basin/stage rules -> TorchPathSampling build script -> .pt -> monitor validation -> GAScfg.yaml + PathSampling/FFSampling line -> GPUMD -> status/commitor log + restart.xyz`

Validate stopping semantics against the deployed C++ branch. The current interface treats nonzero `status` as terminal in the common/default route; do not assume a richer multistage convention without checking the exact C++ revision.

## Route C: offline trajectory annotation

`trajectory + .pt + cutoff -> per-frame side_array -> model -> shape classification -> extxyz attachment + rectangular CSV`

Attach global CV components to `Atoms.info` and per-atom arrays to `Atoms.arrays`. Resolve ambiguous one-dimensional outputs explicitly with `--attach structure` or `--attach atom`.

## Route D: WTMetaD reconstruction

`WTMetaD .pt + GASGaussian.txt + fes.yaml -> GASrGaussian.txt + GASFES.txt + FES.png`

## Route E: independent OPES

`structure + ordered CVs + explicit OPES/flooding choices -> OPESProcedure build source -> .pt -> OPES contract validation -> OPES GAScfg + run.in -> GPU-Sampling OPES -> OPES_COLVAR/OPES_KERNELS/OPES_STATE.pt -> reweighted FES or flooding kinetics`

OPES does not use `cv_traj` or `bias_traj`. Its mutable compressed-kernel and normalization state is a separate ABI and must run through the `OPES` key, never `GASMD` or `MetaD`.

Check that the `.pt` contains exactly one chosen WT Gaussian module with `sigma`, `weight`, `scale`, `temp`, and `bias_factor`; pass `--bias-name` if several match.
