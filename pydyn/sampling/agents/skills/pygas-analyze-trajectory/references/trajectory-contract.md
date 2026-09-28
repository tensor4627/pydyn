# Trajectory annotation contract

## Artifact-aware replay

Resolve manifest input to its selected artifact. `.pt2` execution requires the recorded runtime stack; offline metadata inspection does not. For dual replay use identical atom order, cells, edges and history/state at every frame. Store backend, command, commits, hashes, tolerance, maximum component error, timing and memory in `reproduction.json`; do not compare trajectories produced from different evolving states as if they were fixed-frame inference.

## Input invariants

Every frame must keep the model's atom count, atomic-number order, and valid nonsingular cell for CVs that invert the cell. The default TorchScript path supplies directed ASE cutoff edges and lets the model recompute minimum-image vectors.

Bias and `CVOnlyProcedure` models receive empty history by default; pass `GASGaussian.txt` only when reproducing a history-dependent bias. Monitor models ignore the extra history keys.

## Output levels

| Level | Accepted CV shape | extxyz location |
| --- | --- | --- |
| structure | Any fixed shape, flattened | `Atoms.info[PREFIX_i]` |
| atom | `(N,)` or `(N,F)` | `Atoms.arrays[PREFIX]` |

Shape alone cannot resolve a one-dimensional length-`N` structure vector versus per-atom scalar. Use explicit `--attach` or retain a scientific manifest with `level`, `shape`, `unit`, `reduce`, and component names.

Common per-atom outputs are coordination, Q4/Q6, tetrahedrality, environment similarity, and NEP descriptors. Common structure outputs are global Q6, volume, cell parameters, torsions, pair-distance mean, pair entropy, and assembled CV vectors.

## Units and naming

The repository generally assumes Angstrom positions/cells and eV energies. Dimensionless order parameters remain unitless; torsions are radians; volume is Angstrom cubed before scale; pair entropy embeds the repository's eV/K Boltzmann constant. Record units outside extxyz.

Do not overwrite existing info/array keys without explicit permission. Use stable ASCII prefixes and a rectangular CSV with `frame`, then flattened CV components, plus status/bias when requested.

## Parity and failure cases

- Compare wrapped translations and variable cells.
- Reject changed species/order, missing cell where required, variable CV shapes, NaN/Inf, and property collisions.
- Test zero, one, and many frames; empty neighbor sets; CPU float64; and the target CUDA environment.
- Some older CV implementations use inconsistent row/column cell conventions or hard-coded CUDA tensors. Validate each selected CV instead of assuming all layers are offline-safe.
