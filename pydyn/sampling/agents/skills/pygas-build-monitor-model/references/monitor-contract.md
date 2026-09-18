# Monitor model contract

## Dual ABI

The `.pt` output dictionary remains `status` plus `commitor`. The `.pt2` positional order is `positions, cell, side_array -> status, commitor`. Package and manifest must agree on route, names, dtype and shapes. Status is exact int64; its vocabulary and every inclusive/exclusive threshold belong in scientific metadata and boundary fixtures.

## ABI

The deployed C++ monitor supplies only `positions (N,3)` float64 CUDA, row-vector `cell (3,3)` float64 CUDA, and directed `side_array (M,2)` int64 CUDA. A `TorchPathSampling` model must return:

- `status`: a scalar tensor convertible with `.item<int>()`.
- `commitor`: a one-dimensional tensor with exactly `cv_size` float64 values.

The misspelling `commitor` is fixed on both Python and C++ sides. Do not silently rename it.

Monitor `GASCVlog.txt` rows are status followed by commitor components. The terminal frame can be duplicated when it also lands on `cv_log_interval`.

## Current deployed limitations

- `PathSampling` and `FFSampling` call different C++ `process` overloads, but the richer target-stage logic is in the unexpected overload.
- The FFS call path currently treats any nonzero status as terminal and ignores its passed target stage.
- `target_stage` is parsed only when a `MetaCell` key is present, so normal configs retain the default.
- `cv_log_interval == 0` causes modulo by zero.
- The monitor does not verify atom count, species, output length, or status vocabulary.

Freeze an explicit table in the build artifact, for example `-1 = basin A`, `0 = transition`, `1 = basin B`. Validate the actual C++ behavior before using other stage codes.

## Neighbor and cell cautions

`side_array[:,0]` is the center/source and `side_array[:,1]` the neighbor/destination. GPUMD truncation capacity is configured by `max_neighbors` but the current kernel lacks a safe bounds check. Small periodic boxes can revisit the same cell and create duplicate neighbors. `PCVectorLB` wraps all three fractional components, which differs from partial-PBC ASE behavior. Test skewed and small cells against the exact target build.

## State-table tests

Test one structure strictly inside each basin, one transition structure, exact lower/upper boundaries, and small perturbations on both sides. Record status and commitor from the saved/reloaded `.pt`; then run a minimal GPU-Sampling job and assert the stopping step and log columns.
