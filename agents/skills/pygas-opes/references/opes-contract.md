# OPES state and GPU-Sampling contract

## AOTI state transition

The `.pt2` input contains positions/cell/edges, scalar `opes_step`, and the eight v1 state tensors. Outputs begin with updated state in the same order, followed by CV, bias, force, virial and diagnostics. Kernel arrays have fixed manifest capacity; `nker` is an active mask count. Deposition, merge, recursive merge and rollback are tensor conditions. A capacity failure must return the unchanged last-consistent state except for the failure flag.

`OPES_STATE.pt` remains backend-neutral. Cross-restart tests must cover both directions and compare all state tensors, next step, current bias/force, zed, neff, work, nker and termination status. The AOTI package capacity is static; a larger-capacity restart requires rebuilding the package, while TorchScript retains its established dynamic expansion behavior.

## Scientific semantics

`OPESProcedure` follows the PLUMED `OPES_METAD` / `OPES_METAD_EXPLORE`
update order and uses eV, K, and native CV units.  The current bias is

`V(s) = kBT * bias_prefactor * log(P(s) / Z + epsilon)`.

METAD uses `bias_prefactor = 1 - 1/gamma` and reweighted kernel heights;
EXPLORE uses `bias_prefactor = gamma - 1` and unweighted kernels.  Both use
truncated diagonal Gaussians, PLUMED-style moment-preserving kernel merging,
optional recursive merging, effective-sample-size bandwidth rescaling,
mixed periodic/non-periodic CV components, adaptive sigma, Z normalization,
extra-bias reweighting hooks, excluded deposition regions, and accumulated
work when `calc_work` is explicitly enabled (PLUMED-compatible default: off).
`rct` and `zed` are diagnostics and must not be used as reweighting
offsets.

`_cal_extra_bias` reports an additional bias that is already applied to the
dynamics by another mechanism, matching PLUMED's `EXTRA_BIAS` weighting
semantics.  OPES includes that scalar in kernel/reweighting log weights but
does not apply its force.  Never define a wall only in this hook.

The older `OPESGaussianBias` and `OPESPDGaussianBias` are append-only KDE
approximations.  They remain source-compatible and are also exposed as
`LegacyOPESGaussianBias` / `LegacyOPESPDGaussianBias`; never label their
GASMD results as PLUMED-equivalent OPES.

## Independent dictionary ABI

Run with:

`OPES model.pt GAScfg.yaml [OPES_STATE.pt]`

When the optional checkpoint argument is present, it overrides
`opes_state_path`: GPU-Sampling loads that file and writes subsequent exact
checkpoints back to the same path. Copy the source checkpoint first if it
must remain immutable.

The runtime passes positions, cell, directed neighbor indices, `opes_step`,
and these exact-state tensors:

- `opes_kernel_centers[capacity,D]`
- `opes_kernel_sigmas[capacity,D]`
- `opes_kernel_heights[capacity]`
- `opes_state_scalars[14]`
- `opes_sigma0[D]`, `opes_av_cv[D]`, `opes_av_m2[D]`
- `opes_state_metadata[18+4D]`, covering every option that changes state
  evolution plus sigma and periodic vectors

The model returns the updated state plus `cv_now`, scalar `bias`,
`forces[N,3]`, flat `virial[9]`, `opes_extra_bias`, and OPES diagnostics.
State scalar index 13
is the ABI version (currently 1).  On kernel-capacity exhaustion, the model
rolls back the attempted update and C++ preserves the last paired OPES/atomic
checkpoint rather than overwriting it from a half-step MD state.  Increase
`opes_max_kernels` and resume from that matching pair; the runtime pads the
three capacity tensors when the new capacity is larger.

## Output files

- `OPES_COLVAR`: headered step, bias, CV, force, extra bias, rct, zed, neff, nker, work,
  excluded/status, deposition/merge, logweight, and probability columns.
- `OPES_KERNELS`: headered deposited (pre-compression) center, sigma, height,
  logweight, merge count, and compressed kernel count.
- `OPES_STATE.pt`: exact binary checkpoint with all compressed kernels,
  adaptive statistics, normalization statistics, compatibility metadata, and
  the next MD step.  The runtime rejects a model/metadata mismatch.

KERNELS-only restart is not exact.  Use `OPES_STATE.pt` for scientific
continuation, set `opes_state_interval` equal to the GPU-Sampling
`dump_restart` interval, and prove the paired checkpoint with deterministic
restart replay.  On load, the pre-integration force refresh must not consume
the saved next-step index; compare an uninterrupted run against a split run,
not only two replicas restarted from the same checkpoint.

## Flooding

Override `_cal_excluded_region(cv)` so it is nonzero in the transition region;
override `_cal_status(cv)` and `_cal_committor(cv)` for source/target basins.
Set `opes_stop_on_status: true` in GAScfg only after auditing basin boundaries.
The GPU-Sampling runtime then saves both `OPES_STATE.pt` and `restart.xyz` on
the requested terminal status.

For kinetics, the transition-state region must remain bias-free, the flooding
barrier must remain below the effective physical barrier, and multiple
independent first-passage trajectories are required.  The acceleration factor
uses the time average of `exp(beta * total instantaneous bias)` up to first
passage.
