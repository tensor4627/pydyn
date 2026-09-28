---
name: pygas-analyze-trajectory
description: Compute pyGAS CVs frame by frame from ASE trajectories using `.pt`, `.pt2`, or manifest artifacts, attach structure/per-atom results, and write reproducible extxyz/CSV comparisons. Use for offline CV, committor, metadata, or backend parity analysis.
---

# Analyze and Annotate a pyGAS Trajectory

## Artifact formats

Accept `.pt`, `.pt2`, or manifest input. For `.pt2`, read route, output order, dtype, CV level/units, and capacities from the manifest, and require the analysis host to match the recorded toolchain. Replay identical frames with both backends, record maximum component errors and hashes, and never substitute `.pt` after an AOTI load failure.

Read [references/trajectory-contract.md](references/trajectory-contract.md), then run `scripts/analyze_trajectory.py`.

## Run the analysis

Use `MODEL.pt TRAJECTORY --output annotated.extxyz --csv cv.csv --plot cv-time.png --cutoff RC --attach structure|atom|auto`. Pass `--cv-size` when the scripted model does not expose it and `--history GASGaussian.txt` only when reproducing history-dependent bias values.

The script builds a directed ASE neighbor list per frame, supplies the full pyGAS input dictionary, extracts `cv_now` or `commitor`, validates fixed atom count/species/order, classifies or enforces result level, attaches data, and writes a rectangular CSV sidecar. `--plot` renders the flattened CV components against frame index.

## Choose attachment level deliberately

- `structure`: flatten fixed-size output and write `PREFIX_0`, `PREFIX_1`, ... to `Atoms.info`.
- `atom`: require first dimension or flat length equal to atom count and write `PREFIX` to `Atoms.arrays`.
- `auto`: useful for unambiguous `(N,F)` versus small global vectors. A one-dimensional length-`N` output is scientifically ambiguous; prefer an explicit mode or manifest.

Do not overwrite an existing property unless `--overwrite` is set. Preserve original frame metadata and report CV units separately; extxyz does not encode physical units.

## Verify the result

Read the written extxyz back with ASE. Check frame count, atom order, property shape, finite values, and at least one analytically understandable frame. For periodic CVs compare a lattice-translated equivalent. Report any difference between ASE neighbor behavior and GPUMD's deployed neighbor kernel.
