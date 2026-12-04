# pyGAS Beginner Guide

Developers should also read the [repository developer guide (Chinese)](https://gitlab.com/tensor4627/pygas/-/blob/123e43258f89f71d5b3eedc332b4f8be30ca5c2d/manual/DEVELOPER_GUIDE_CN.md), which consolidates repository architecture, tensor/state interfaces, extension points, GPU-Sampling integration, test evidence, and known limitations. This beginner guide focuses on user workflows and scientific definitions.

pyGAS defines collective variables (CVs) and bias potentials in PyTorch, then passes a saved TorchScript model to a GPUMD build with the GPU-Sampling interface. Keep every real task in the git-ignored `workspace/<task>/`: inputs, model, and `GAScfg.yaml` in `simulation/`; raw GPUMD outputs in `results/`; trajectory annotations, CV-time plots, and free-energy analysis in `analysis/`. The repository can then retain reproducible scripts, YAML, and documentation without publishing local structures, models, or results.

> Scientific choices are not software defaults. Record or explicitly choose atom groups, atom/type ordering, units, periodic conventions, neighbour cutoff, CV boundaries, and FES grids. The formulas below explain the calculation; they do not choose parameters for a system.

### Deployment artifacts and CUDA compatibility

The existing `GASCVModel.pt` generation, `forward(Dict[str, Tensor])` ABI, old workflow/build scripts, and `run.in` remain unchanged. Workflow v2 can use `export_model_bundle` to add `GASCVModel.pt2` and `GASCVModel.manifest.json` under the same stem. GPU-Sampling selects the loader from the `.pt`/`.pt2` suffix without changing positional command arguments. An explicit `dual` build installs all three files atomically; the old standalone `.pt` workflow is independent of AOTI build success.

A `.pt2` is a Linux CUDA deployment binary, not a portable interchange format. Producer and loader must exactly match PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, and GPU compute capability, and satisfy manifest dtype, atom/CV, neighbour/history, and OPES-capacity ranges. Mismatch is a hard error with no silent fallback. PyTorch 2.13.0 has an official cu129 build, making CUDA 12.9 the primary AOTI lane; it has no cu118 build, so CUDA 11.8 retains the existing `.pt` compatibility lane. Other CUDA variants may use separately generated matching `.pt2` packages; a cu129 package must not be reused by cu118/cu132 loaders.

Bias/CVOnly `.pt2` inputs are ordered as `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums`, with `cv_now, bias, forces, virial` outputs. Monitor maps three structure tensors to `status, commitor`. OPES additionally passes and returns eight exact-state tensors. The export path uses explicit functional gradients and materializes zeros for disconnected inputs, so it does not need `0 * positions/cell` graph links; compatibility links remain in the old TorchScript implementation.

For OPES under PyTorch 2.13/cu129, the AOTI builder forcibly disables Inductor buffer reuse and inplace buffers so zero-valued scalar diagnostics, including initial-step outputs, cannot share output storage incorrectly. Callers cannot override this correctness setting, and the manifest records it in `aoti_compile_options`; other routes retain their requested/default compiler settings. The package still performs the strict numerical self-check, without relaxed tolerances or TorchScript fallback.

## 1. CVs, switch functions, and NEP-descriptor ML CVs

### 1.1 From a structure to a CV

For periodic structures, many layers first construct directed neighbour edges using a minimum-image displacement:

$$
\mathbf r_{ij}=\left[(\mathbf R_j-\mathbf R_i)\mathbf H^{-1}-\operatorname{round}\left((\mathbf R_j-\mathbf R_i)\mathbf H^{-1}\right)\right]\mathbf H .
$$

Here `cell=H` stores lattice vectors by rows, `side_array[:,0]` is the centre atom, and `side_array[:,1]` is its neighbour. Positions, cells, and distances normally use Å; energies use eV; temperatures use K. GPUMD deployment uses CUDA `float64`, so validate shape, finiteness, atom count, and atom order on representative structures both before and after saving `.pt`.

The usual data flow is `Neighbor` → `CV` → `Switch/Reduce` → a fixed-size `cv_now` → biasing or logging. A per-atom result does not automatically become a global CV: explicitly define a mean, sum, minimum, or selected subset.

### 1.2 Smooth switch functions

A switch function maps a distance or scalar smoothly to a 0–1 contact/bond value. It avoids discontinuous forces and can weight neighbours. Let the input be `r`.

| Layer | Formula and role | Parameters |
| --- | --- | --- |
| `MoreThanCubic` | With $u=\mathrm{clip}[(r-d_0)/(d_{max}-d_0),0,1]$, returns $3u^2-2u^3$: 0 at small `r`, 1 at large `r`. | `d0`: onset; `dmax`: value 1. Both use the units of `r`. |
| `LessThanCubic` | With the same $u$, returns $1-3u^2+2u^3$: 1 at small `r`, 0 at large `r`. | `d0`, `dmax`; require `dmax>d0`. |
| `LessThanRational` | $x=\max[0,(r-d_0)/r_0]$, $s=(1-x^n)/(1-x^m)$, normalized with its cutoff value $s_c$ as $(s-s_c)/(1-s_c)$. Often used for continuous coordination. | `d0`: shift; `r0`: decay scale; `nn`, `mm`: sharpness; `cutoff`: normalization reference. Avoid values at which the denominator is zero. |
| `LessThanRationalProtect` | $s=(1+x^n)^{-1}$, also cutoff-normalized; values above `cutoff` are forced to 0 and the result is clipped to [0,1]. | Same parameters; prefer it when a protected hard cutoff is required. |
| `Mean` | $\bar x=N^{-1}\sum_i x_i$. | No parameter; often turns a per-atom CV into one scalar. |
| `SoftMin` | $-\lambda^{-1}\log\sum_i e^{-\lambda x_i}$, a differentiable approximation to $\min_i x_i$. | Larger `lam` is closer to a minimum but sharper numerically; `dim` is the reduction dimension. |
| `Mininum1D` (legacy spelling) | $\beta/\log\sum_i\exp(\beta/x_i)$. | `beta` has the input unit; values near zero are unstable. Avoid it for new work unless tested specifically. |

Plot a proposed switch and inspect it at typical bond lengths, shell gaps, and at `neighbor_rc`. `neighbor_rc` must cover every distance for which the switch/CV can contribute; otherwise GPUMD will never provide those neighbours to the model.

### 1.3 Built-in CVs and their targets

| Family | Layer | Output and target |
| --- | --- | --- |
| Coordination and local order | `CoordNum` | Per centre atom $C_i=\sum_j s(r_{ij})$; reduce with `Mean` for an average coordination. |
| Structural order | `Q4`, `Q6` | Steinhardt order parameters from switch-weighted spherical harmonics $Y_{lm}(\hat r_{ij})$. `Q6` also offers `local_q6` and `global_q6`; generically $Q_l=\sqrt{4\pi/(2l+1)\sum_m|q_{lm}|^2}$. Useful for crystal/liquid and local-orientation discrimination. |
| Tetrahedrality | `Tetrahedral` | For neighbour pairs within `cutoff`, accumulates $(\cos\theta+1/3)^2$; the implementation returns $1-3\sum(\cos\theta+1/3)^2/8$. Ensure the neighbour population and normalization match the scientific definition. |
| Cell | `Volume`, `CellParam6d` | `Volume` is $\det H/scale$; `CellParam6d` takes six independent entries of the symmetric cell tensor divided by `scale`. Useful for phase transitions, strain, and NPT response. |
| Local environment | `EnvSim` | Compares local environments with reference `.xyz` data using `sigma`, `lambda_`, and optional type weighting. Reference structures, types, and order are part of the model. |
| Geometry/selection | `GeoCenter`, `GroupVector`, `ZoneSelect`, `IdxSelection` | Centre of selected atoms, vectors between specified groups, atoms inside a Cartesian box, and selected atom pairs. The latter three commonly return a value plus indices or an edge set, so add an explicit downstream operation before treating them as a final CV. |
| Torsion and distance | `Torsion`, `PeriodicTorsion`, `PairwiseDistanceMean` | Torsions are radians; `PeriodicTorsion` uses minimum-image bond vectors and is preferable for periodic systems. `PairwiseDistanceMean.forward` returns the mean nearest-neighbour distance. Both follow the GPUMD/ASE row-lattice-vector convention and run on CPU or CUDA; periodic image selection is detached from autograd while the final Cartesian reconstruction retains cell gradients. |
| Entropy and distributions | `PairEntropy`, `Wasserstein1D` | `PairEntropy` integrates a Gaussian-smoothed radial distribution using `sigma`, `r_ic/r_oc`, and `dx`. `Wasserstein1D` uses KDE/histograms to turn a 1-D distribution change into a scalar distance. |
| Discriminator | `GaussianDiscriminator` | Gives the posterior probability for one of two Gaussian classes from a 2-D input. `mu1/mu2` and `cov1/cov2` come from labelled/training data and covariances must be positive definite. |

### 1.4 Machine-learning CVs based on NEP descriptors

`NEPDescriptor3b` and `NEPDescriptor3bOptimized` produce a fixed-length two-body/three-body descriptor for every atom; they do not, by themselves, produce a trained scalar CV. For cutoff $r_c$, their smooth cutoff is

$$
f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]\quad(r\le r_c),\qquad x=2r/r_c-1 .
$$

For centre atom $i$ and neighbour type $t$, the two-body feature is

$$
G^{(2)}_{i,n,t}=\sum_{j\in t}f_c(r_{ij})T_n(x_{ij}),
$$

where $T_n$ is a Chebyshev polynomial. For neighbour pairs $j<k$, the three-body feature accumulates

$$
G^{(3)}_{i,n,l,(t,u)}=\sum_{j<k} f_c(r_{ij})f_c(r_{ik})T_n(x_{ij})T_n(x_{ik})P_l(\cos\theta_{jik}),
$$

where $P_l$ is a Legendre polynomial and `(t,u)` is an unordered neighbour-type pair. The output shape is `(N,F)` with

$$
F=n_{radial}n_{types}+n_{ang\_radial}n_{ang\_l}\,n_{pairs},\quad n_{pairs}=n_{types}(n_{types}+1)/2 .
$$

`cutoff` is the descriptor visibility radius; `n_radial` controls two-body radial resolution; `n_ang_radial` and `n_ang_l` control three-body radial/angular resolution; `atomic_types` fixes the element-to-type-slot mapping. The optimized implementation has the same target but uses moments to avoid explicit triplet enumeration.

To make an ML-CV, define and save the next operation explicitly: per-atom descriptor → atom-group mean/sum → PCA, linear weights, neural network, or `GaussianDiscriminator` → one or more CV components. Training data, labels, normalization mean/standard deviation, atom group, feature order, and reducer should be TorchScript buffers or traceable YAML metadata. NEP descriptors help build translation/global-rotation invariant local representations, but do not automatically guarantee robustness to atom reordering, partial PBC, or environments beyond the cutoff. Test wrapped translations, empty neighbours, atom ordering, and parity with the target GPU neighbour list.

## 2. MetaD workflow and bias families

### 2.1 How MetaD works here

MetaD leaves the CV definition unchanged and accumulates a potential in visited CV space, pushing the system away from already sampled regions. For current CV $\mathbf s$ and historical centres $\mathbf s_k$, ordinary Gaussian bias is

$$
V(\mathbf s)=\sum_k w_k\exp\left[-\frac12\sum_{a\in A}\frac{\Delta s_{a,k}^2}{\sigma_a^2}\right].
$$

`sigma[a]` is the hill width of CV component `a`; `weight` is its height in eV. `scale[a]==0` removes that component from the Gaussian distance, but it remains in `cv_now` and history; it does not remove the component from the model. Periodic-CV variants use each `[min,max]` row of `cv_wrap` to form wrapped differences.

Subclass `MetaDProcedure` or `WTMetaDProcedure` and return the bias energy plus current CV from `_cal_bias`. The base class differentiates with respect to positions and cell, then writes force $\mathbf F=-\partial V/\partial\mathbf R$, virial, `bias`, and `cv_now`. CV graphs must therefore be differentiable and their output dimension must equal `GAScfg.yaml:cv_size`.

Recommended workflow:

1. Freeze structure, atom order, CV definition, units, bounds, periodicity, `neighbor_rc/max_neighbors`, and `cv_size`.
2. For v1, save `torch.jit.script(model)` to `.pt` exactly as before. For v2, `export_model_bundle` may atomically create `.pt`, `.pt2`, and the manifest. Reload the actual deployment artifact in both cases.
3. Run `pygas-check-gpumd-contract` on representative structures and inspect bias, CV, force, virial keys/shapes/dtypes/finiteness and force direction; for `.pt2`, also verify manifest versions and dynamic ranges.
4. Generate matching `simulation/GAScfg.yaml` and `results/run.in.snippet`; only then perform a minimal run with the target CUDA/libtorch/GPUMD build.

The bias route uses `GASMD MODEL simulation/GAScfg.yaml`, where `MODEL` may be `.pt` or `.pt2` (`MetaD` is also accepted in the deployed route). At minimum, `GAScfg.yaml` must align `n_atoms`, `cv_size`, `neighbor_rc`, `max_neighbors`, all intervals, and `max_cv_nums` with the model and planned trajectory length.

### 2.2 Available biases

| Bias layer | Role | Key parameters and use |
| --- | --- | --- |
| `MetaDGaussianBias` | Ordinary MetaD with fixed-height Gaussian hills. | `sigma`, `weight`, `scale`, optional `clamp_factor`. Start with a width that resolves known basins without being far narrower than thermal fluctuations. |
| `MetaDPDGaussianBias` | Ordinary MetaD for periodic CVs. | Add `cv_wrap=[[min,max],...]`, one row for every CV component. |
| `WTMetaDGaussianBias` | Well-tempered MetaD: hills decrease with historical bias, $w_k=w\exp[-V_k/(k_BT(\gamma-1))]$. | `temp>0`, $\mathrm{bias\_factor}=\gamma>1$, `sigma`, `weight`. Use when late sampling should gradually converge instead of filling indefinitely. |
| `FFWTPDMetaDGaussianBias` | Periodic well-tempered MetaD. | WTMetaD parameters plus `cv_wrap`. |
| `OPESGaussianBias` | Legacy append-only OPES-like compatibility layer; it is not equivalent to PLUMED OPES. | Reproduce old models only. New work uses `OPESProcedure` and the independent `OPES` key in Section 3. Exported alias: `LegacyOPESGaussianBias`. |
| `OPESPDGaussianBias` | Periodic form of the same legacy compatibility layer. | Old models only. Exported alias: `LegacyOPESPDGaussianBias`. |
| `FlexibleWallBias` | Quadratic lower and upper walls outside a chosen region. | `lb/ub` initial bounds, `lk/uk` force constants, `lstep/ustep` bound motion per stored history entry, `lgrow/ugrow` force-constant growth. Fixed equal bounds/constants implement an umbrella. |

The implemented wall is $V_{wall}=\frac12k_l\min(s-l,0)^2+\frac12k_u\min(u-s,0)^2$. After `h` stored CVs, bounds become `lb+h*lstep` and `ub+h*ustep`, and the constants may grow. A wall confines a sampling region; it does not cure an inadequate CV or inappropriate hill parameters.

### 2.3 Output, reweighting, and evidence of convergence

Bias-route `GASCVlog.txt` rows are `bias, CV_0, ..., CV_(D-1), mean_bias_force`. `GASGaussian.txt` stores deposition records, `bias, CV_0, ...`; it is not an ordinary CV trajectory. Supply it as the third GPUMD route argument when restarting.

For a well-tempered Gaussian model, run:

```text
pygas reweight MODEL_OR_MANIFEST results/GASGaussian.txt analysis/fes.yaml
```

This writes `GASrGaussian.txt`, `GASFES.txt`, and `FES.png` unless paths are overridden. `fes.yaml` needs equal-length `grid_min`, `grid_max`, and `grid_bins`/`grid_num`; it can also set `rct_stride`, `cv_labels`, and `max_free_energy`. Never pass `GASCVlog.txt` directly as a hill file. Recovering hills from a 1-D CV log first requires validation of storage/log intervals and bias phase.

A smooth FES is not proof of convergence. Report hill count, grid, periodic handling, sampled coverage, independent-trajectory overlap, 75%–100% surface changes, tail hill height, and effective sample size. Stability only inside disjoint sampled regions does not justify a global free-energy difference.

## 3. PLUMED-style OPES

### 3.1 Why OPES has an independent key

A mature OPES implementation cannot be obtained by replacing only the MetaD hill-height formula. It must preserve compressed kernel centres, widths, and heights together with `counter`, `sum_weights`, `sum_weights2`, `Zed`, KDE normalization, adaptive-width statistics, and the first-update flag. `OPESProcedure` therefore has an independent state-dictionary ABI. GPU-Sampling runs it with:

```text
OPES MODEL simulation/GAScfg.yaml [results/OPES_STATE.pt]
```

When the fourth argument is present, it overrides `opes_state_path`: GPU-Sampling loads that file and writes subsequent exact checkpoints back to the same path. Copy the source checkpoint before continuation if it must remain immutable.

The old `GASMD`/`MetaD` route and its `cv_traj`/`bias_traj` semantics remain unchanged. An OPES state is not interchangeable with `GASGaussian.txt`. Subclass `OPESProcedure` and implement `_cal_cv(pos, cell, side_array)`. The constructor mapping must contain `Settings.cv_size` and `OPES`; energies are eV, temperature is K, and sigma/periodic bounds use each CV's native units.

### 3.2 `METAD`, `EXPLORE`, and kernel compression

`mode: METAD` estimates the reweighted unbiased distribution and applies

$$
V_n(\mathbf s)=k_BT(1-1/\gamma)\log[P_n(\mathbf s)/Z_n+\epsilon].
$$

`mode: EXPLORE` estimates the sampled well-tempered target distribution, uses unweighted kernels, and changes the bias prefactor to $\gamma-1$. The former aims to stabilize a reweighted FES quickly; the latter lets the bias change more strongly and is useful for exploring a new system or diagnosing a degenerate CV. Both follow PLUMED's first-update skip, deposit on `pace`, apply Silverman bandwidth shrinkage, and recursively merge nearby Gaussian kernels by moment matching. Compression usually keeps the active-kernel count far below the number of depositions; `compression_threshold: 0` disables it and can be expensive.

Record at least `mode`, `temperature`, `barrier`, `bias_factor`, `pace`, `sigma` or `ADAPTIVE`, `sigma_min`, per-component `periodic_min/periodic_max`, `compression_threshold`, `fixed_sigma`, `recursive_merge`, and `no_zed`. Set the two periodic bounds equal for a nonperiodic component. Missing `epsilon`, `kernel_cutoff`, and `adaptive_sigma_stride` use PLUMED's default relationships. Like PLUMED's `CALC_WORK`, `calc_work` is off by default.

The current implementation supports the single-walker mathematics of `OPES_METAD` and `OPES_METAD_EXPLORE`, full kernel summation, mixed periodic CVs, an `EXTRA_BIAS` model hook, excluded regions, kernel merging, and exact-state restart. PLUMED MPI multiple walkers, its experimental kernel neighbour list, and `OPES_EXPANDED` are not implemented and must not be reported as equivalent.

`_cal_extra_bias` must return the energy of an additional bias that is already applied to the dynamics by another mechanism. OPES includes it in deposition and reweighting weights but does not apply its force; defining a wall only in this hook is invalid.

### 3.3 Output, exact restart, and reweighting

OPES-specific `GAScfg.yaml` fields are `opes_max_kernels`, `opes_state_interval`, `opes_state_path`, `opes_kernels_path`, `opes_stop_on_status`, and `opes_stop_status`. Runtime files are:

- `OPES_COLVAR`: a `#! FIELDS` time series containing `bias`, ordered CVs, `extra_bias`, `rct`, `zed`, `neff`, `nker`, `work`, excluded/status values, and deposition/merge diagnostics.
- `OPES_KERNELS`: one audit record for every actual deposition, with centre, width, height, and log-weight. It is not an exact state.
- `OPES_STATE.pt`: complete tensor state, next-step index, and model-parameter metadata. Exact restart is accepted only when metadata and capacity are compatible.

Set `opes_state_interval` equal to GPU-Sampling's `dump_restart` interval so each OPES checkpoint has a matching full-step `restart.xyz`. If kernel capacity is exhausted, the attempted update is rolled back and the last paired checkpoint is preserved; increase `opes_max_kernels` and restart from that pair.

After loading that pair, GPU-Sampling's pre-integration force refresh only recomputes forces for the checkpoint structure; it does not advance or duplicate OPES state. The first integrated step consumes the saved `next_step`.
Atomic restart cell values, positions, masses, and velocities are written with 17 significant digits. Split replay should require bitwise-identical OPES tensors and compare atomic values at binary64 machine precision after unit conversion; identical text-file hashes are not required.

PLUMED's `rct`/`c(t)` and `zed` are convergence diagnostics, not reweighting offsets. Use umbrella weights from the instantaneous total bias, $w_t\propto\exp[\beta(V_t+V_t^{extra})]$:

```text
pygas opes-reweight results/OPES_COLVAR analysis/opes-fes.yaml \
  --fes-out analysis/OPES_FES.txt --npz-out analysis/OPES_FES.npz \
  --png-out analysis/OPES_FES.png --summary-out analysis/OPES_FES_summary.json
```

The command creates parent directories for every output and renders PNG files
with the headless Agg backend, so it works directly in terminals, WSL, and CI.

`opes-fes.yaml` supplies `cv_columns`, `temperature`, `bins`, `lower`, `upper`, and `periodic`; for a model with an extra bias, add `extra_bias_columns: [extra_bias]`. Report effective sample size, finite-grid coverage, blockwise FES changes, and independent repeats rather than only a smooth contour plot.

### 3.4 OPES flooding and path exploration

Flooding uses the same OPES state machine, while the model overrides `_cal_excluded_region(cv)` so the transition region is nonzero and receives no kernels. It can also override `_cal_status(cv)` and `_cal_committor(cv)`, for example `-1=source basin, 0=transition, 1=target basin`. With `opes_stop_on_status: true`, GPU-Sampling saves both OPES and atomic restart states before stopping at the requested terminal status.

Analyze independent flooding trajectories with:

```text
pygas opes-flooding results/run-*/OPES_COLVAR --config analysis/flooding.yaml \
  --summary-out analysis/OPES_flooding_summary.json \
  --png-out analysis/OPES_flooding_times.png
```

`flooding.yaml` must provide `temperature` and `time_step`, where `time_step` is the physical time per MD step rather than the interval between logged rows. The analysis integrates $\exp(\beta V)$ on the actual `step` axis up to the first target hit, so nonuniform output intervals are handled explicitly. Interpret the result kinetically only after verifying that the transition region is unbiased, source/target boundary tests pass, trajectories are independent, and enough target events were observed.

## 4. CVOnly, FFS, and PathSampling

### 4.1 CVOnly: an unbiased CV logger

`CVOnlyProcedure` implements only `_cal_cv(pos, cell, side_array)`. It returns `cv_now` and fixed zero scalar `bias`, zero `(N,3)` `forces`, and zero nine-component `virial`. Run it through `GASMD model.pt GAScfg.yaml` as a zero-bias CV logger, not as a MetaD driver or a path monitor.

Use it to test whether a CV separates states, annotate existing trajectories, compare structures, or log CVs in unbiased MD. For per-atom `(N,)` or `(N,F)` output, record `level: atom`; for a fixed structure vector, record `level: structure`, unit, component order, and reducer.

Example offline trajectory annotation:

```text
python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py \
  simulation/GASCVModel.pt results/trajectory.xyz \
  --output analysis/annotated.extxyz --csv analysis/cv.csv \
  --plot analysis/cv-time.png --cutoff <neighbor_rc> --attach structure
```

The script constructs directed ASE neighbours frame by frame, extracts `cv_now` (or a monitor `commitor`), and checks atom count, species/order, stable shape, and finite values. `--attach atom` versus `--attach structure` is a scientific choice that cannot reliably be inferred from a one-dimensional length-`N` result.

### 4.2 PathSampling and FFS: a separate monitor ABI

Path sampling and forward-flux sampling subclass `TorchPathSampling` and implement `_cal_commitor(pos, cell, side_array)`. They are not aliases for `CVOnlyProcedure` and do not consume MetaD history. A monitor must return:

| Output key | Requirement |
| --- | --- |
| `commitor` | A fixed-length one-dimensional `float64` tensor with length exactly `GAScfg.yaml:cv_size`. The misspelling is fixed by the deployed C++ ABI. |
| `status` | A tensor convertible to one scalar integer describing the current state. |

The route lines are `PathSampling model.pt GAScfg.yaml` and `FFSampling model.pt GAScfg.yaml`. Monitor `GASCVlog.txt` rows are `status, commitor_0, ...`; the terminal frame can be duplicated if it also hits the log interval.

Scientifically, PathSampling uses a committor/state table to identify basins and transition paths. FFS uses ordered interfaces to track rare-event flux from A to B. In either case, freeze a status truth table in the build script or task YAML, for example `-1=basin A, 0=transition, 1=basin B`, then test structures in every basin, at every boundary, and with perturbations on either side.

> The currently deployed GPUMD monitor route has known limitations: Path/FFS C++ overload routing and `target_stage` parsing are inconsistent, and the FFS path treats every nonzero `status` as terminal. In normal configurations `target_stage` may not take effect. Before production FFS, run a small job on the exact GPU-Sampling revision in use and verify stopping steps and log columns; a Python unit test alone is insufficient.

### 4.3 Common task layout and checks

Create a task with:

```text
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py init <task> \
  --structure <structure.xyz> --workspace workspace --mode bias|cvonly|path|ffs|opes \
  --cv-size <D> --neighbor-rc <rc> --max-neighbors <K>
```

It creates `input/`, `simulation/`, `results/`, `analysis/`, and `task.yaml`, and writes a mode-correct `GAScfg.yaml` and `run.in.snippet`. Then validate the selected `.pt`/`.pt2` deployment artifact with a representative structure; completing a build script is not sufficient. Choose `max_neighbors` with a measured density safety margin: neighbour or OPES kernel-capacity exhaustion is an explicit hard failure, and the failed trajectory must not be analyzed.

## 5. Graph workflow editor (graph-gui)

### 5.1 Start and global settings

After installing the project, for example with `pip install -e .`, launch:

```text
pygas gui --open
```

This opens the local graph editor; the legacy form builder remains at `/builder`. The header’s **Language** menu switches Chinese and English while retaining the word `Language` in both locales. The rounded switch toggles light/dark appearance.

Use **Global configuration** to set repository directory, work root, workspace, task name, structure path, neighbour cutoff/capacity, and task-relative paths for the build script, `.pt`, `GAScfg.yaml`, and `run.in`. Work root defaults to `workspace/` under the selected repository; workspace defaults to that root and may instead be its child. Windows users can choose folders with **Browse**. For safety, workspace must remain inside work root and all generated artifacts must remain inside `workspace/<task>/`.

### 5.2 Build a graph, connect it, and generate files

Click palette cards to add `Inputs`, `Neighbor`, `CV`, `Switch`, `Reduce`, `Bias`, and `Outputs` nodes. `Inputs` and `Outputs` are recoverable Flow nodes: add them again from Flow if they are deleted. A `metad` graph needs one Bias node; `cvonly` and `opes` graphs reject legacy Bias nodes. In `opes` mode, edit an explicit `settings.opes` mapping in global configuration; the editor renders an `OPESProcedure` model and the independent `OPES` run line. Every mode requires exactly one Inputs, Outputs, and Neighbor node.

Click an output port to start a connection; a dashed line follows the pointer. Click a compatible input port to finish it. Click a node to edit its layer and parameters. Click an edge to inspect source/target and port types in the right panel and disconnect it there. Deleting a node removes attached edges; Escape cancels a pending connection. Drag the bottom canvas to inspect a large workflow; edges have a wider hit target than their visible line.

The graph compiler derives the final `cv_size` from CV output metadata rather than counting links into Collect. For example, a directly collected `CellParam6d` contributes six components, while a Reduce node always contributes one. Atom- or edge-dependent dynamic outputs must pass through Reduce; record a positive integer `output_size` on a workflow node only when its fixed shape is known explicitly.

Suggested sequence:

1. Set the structure path and essential parameters, then connect a complete path from Inputs to Outputs.
2. **Save** the portable `workflow.yaml`; it also writes a readable `workflow.md`.
3. Use **Generate** to inspect the static `simulation/build_model.py` rendered from the graph.
4. Use **Build** to create `.pt` and automatically perform one contract validation. Still make a minimal run on the target CUDA/libtorch/GPUMD environment.

Every task contains:

| File | Purpose |
| --- | --- |
| `workflow.yaml` | Canonical editable graph/parameter source, suitable for sharing and version control. |
| `workflow.md` | Rendered summary of nodes, edges, and settings. |
| `simulation/build_model.py` | Reviewable build script rendered from the graph. |
| `simulation/GASCVModel.pt` | TorchScript artifact for GPUMD. |
| `simulation/GASCVModel.pt2` | Optional workflow-v2 Linux/CUDA AOTInductor package. |
| `simulation/GASCVModel.manifest.json` | Bundle ABI, science parameters, dynamic ranges, environment, and hashes. |
| `simulation/GAScfg.yaml` | Configuration consistent with CV dimension, neighbour list, and route. |
| `simulation/run.in.snippet` | Mode-correct line to insert into a real `run.in`. |

You may edit `workflow.yaml` outside the UI, then use **Load YAML** to read and redraw it. Keep machine-specific absolute paths out of shared YAML: the editor saves task-relative output paths. The generated script is a rendering of YAML, so change YAML and regenerate for maintainable updates.

### 5.3 Troubleshooting order

1. Graph validation fails: confirm one Inputs/Neighbor/Outputs, complete compatible port connections, no legacy Bias in CVOnly/OPES, a Bias in MetaD, and explicit dimension-matched OPES sigma and periodic bounds.
2. Build fails: inspect layer parameters, atom groups, and reducer; make the final `cv_size` agree with every `sigma/scale/cv_wrap` length.
3. Contract validation fails: inspect the saved `.pt`, structure atom count/order, invertible cell, cutoff coverage, and output shape.
4. Only GPUMD fails: inspect CUDA/libtorch compatibility, the real neighbour list, `max_neighbors`, `GAScfg.yaml` intervals, and the `run.in` route. CPU success does not prove deployed success.

## Pre-handoff checklist

- Save the build script, `workflow.yaml`, task manifest, and final `.pt`; reload and validate the saved model.
- Record CV names, component order, units, atom groups, periodicity, neighbour settings, bias/wall parameters, and FES grid.
- For OPES, retain the complete `OPES_STATE.pt`; never treat `OPES_KERNELS` as an exact restart. Report ESS and block convergence for reweighting, and basin/excluded-region truth tables plus successful-event count for flooding.
- Keep `simulation/GAScfg.yaml`, `results/run.in.snippet`, logs, and analysis in the task directory; do not put real calculation data in repository root.
- Verify a minimal GPU-Sampling run before production, and report coverage and known limits for FES or FFS conclusions.
