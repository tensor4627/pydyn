# Bias model contract

## Dual ABI

TorchScript keeps `forward(Dict[str, Tensor])`. AOTI receives ordered tensors `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums` and returns `cv_now, bias, forces, virial`. The C++ runner narrows history to the valid prefix and rejects counts outside `0..max_cv_nums`. The export gradient graph returns explicit zero tensors for disconnected structure inputs; it never depends on `.grad`, in-place dictionary mutation, `backward()`, or zero-valued graph links.

## Procedure ABI

GPUMD calls `Dict[str, Tensor] -> Dict[str, Tensor]` with `positions (N,3)`, row-vector `cell (3,3)`, directed `side_array (M,2)`, allocated `cv_traj (H,D)`, allocated `bias_traj (H,)`, and scalar int32 `saved_cv_nums`. Runtime tensors are CUDA float64.

Required outputs are `cv_now (D,)`, scalar `bias`, `forces (N,3)`, and nine flattened `virial` values. The procedure slices histories to `saved_cv_nums`; test empty and nonempty prefixes.

## Bias families

| Class | Purpose | Distinction |
| --- | --- | --- |
| `MetaDGaussianBias` | Ordinary Gaussian hills | Current `forward` still accepts a dummy `bias_traj`. |
| `MetaDPDGaussianBias` | Ordinary periodic-CV hills | `cv_wrap` has one `[min,max]` row per CV. |
| `WTMetaDGaussianBias` | Well-tempered MetaD | Require `temp > 0` and `bias_factor > 1`. |
| `FFWTPDMetaDGaussianBias` | Periodic WTMetaD | Align wrap rows to all CVs. |
| `OPESGaussianBias` | Legacy append-only OPES-like KDE | Source compatibility only; not PLUMED-equivalent. |
| `OPESPDGaussianBias` | Legacy periodic append-only KDE | Source compatibility only; not the independent OPES ABI. |

New PLUMED-style OPES work must use `OPESProcedure`, `$pygas-opes`, and the independent GPU-Sampling `OPES` key.
| `FlexibleWallBias` | Fixed or moving quadratic walls | Equal bounds/constants implement an umbrella. |

`scale == 0` removes a component from Gaussian distance evaluation, not from `now_cv`, history, or `cv_size`.

## CV composition

- `CoordNum`, `Q4`, `Q6`, `Tetrahedral`, and `EnvSim` normally return `(N,)`; reduce or preserve them explicitly.
- `Volume` is scalar; `CellParam6d` has six values; NEP descriptors are `(N,F)`.
- `GroupVector`, `ZoneSelect`, and `IdxSelection` can return tuples and need an explicit downstream operation.
- `PCVectorTypesFilter` treats bond types as ordered pairs. Include both `[A,B]` and `[B,A]` when both edge directions are needed.
- `PCVectorLB` applies minimum image in all three dimensions. Partial-PBC and strongly skewed cells require explicit parity tests.
- Some older CVs use a column-cell convention or hard-coded CUDA tensors. Audit `forward` before using torsion, geometric-center, or pair-distance layers in CPU/offline workflows.

## Validation

1. Use a nonsingular cell and at least one relevant edge.
2. Compare a wrapped/translated equivalent structure for periodic CVs.
3. Test `sigma`, `scale`, wrap, history, and `cv_size` dimensions.
4. Confirm Angstrom/eV/K conventions and any CV scale.
5. Check finite outputs and force sign away from a switch boundary.
6. Test CUDA/libtorch separately; CPU success alone is insufficient.

## GPUMD handoff

Use `GASMD model.pt GAScfg.yaml` (or accepted `MetaD` alias). A restart adds `GASGaussian.txt`. Bias-route `GASCVlog.txt` rows are bias, current CV components, then mean bias-force magnitude; `GASGaussian.txt` rows are bias followed by deposited CV components.
