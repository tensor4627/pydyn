# CV-only model contract

## Dual ABI

The `.pt` dictionary behavior is unchanged. `.pt2` intentionally uses the Bias/CVOnly six-input ABI and returns the same four tensors, with exact zero bias/forces/virial. The manifest must identify output level, component order, units, reducer, atom order, neighbor limit, and dynamic edge range. A loader may synthesize empty history only for route `cvonly`.

## ABI separation

`CVOnlyProcedure` reads `positions`, `cell`, and `side_array` and writes `cv_now`, zero scalar `bias`, zero `(N,3)` `forces`, and zero nine-value `virial`. Extra history keys are accepted but not required.

This output can be consumed by the GPUMD `GASMD` route as a zero-bias CV logger. It is not compatible with the `PathSampling`/`FFSampling` monitor route, which requires `status` and the fixed misspelling `commitor`.

## Output manifest

Declare:

- ordered component names and flattened `cv_dim`;
- `level: structure|atom`;
- tensor shape before flattening;
- unit and scale;
- atom indices/types and required ordering;
- reducer for per-edge or per-atom intermediates;
- neighbor cutoff and periodic convention.

Common `(N,)` outputs include coordination, Q4/Q6, tetrahedrality, and environment similarity. `CellParam6d` is a six-value structure vector; NEP descriptors are `(N,F)`. Tuple-returning selection/group layers require an explicit downstream operation.

## Checks

Test empty edges, a known small structure, wrapped translation, changed atom order rejection, output shape stability, float64 CPU, saved/reloaded TorchScript, and the target CUDA/libtorch environment. Use explicit trajectory attachment for any one-dimensional length-`N` result.
