#!/usr/bin/env python3
"""Evaluate a pyGAS TorchScript/AOTI model over a trajectory and attach CVs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase.io import iread, write
from ase.neighborlist import neighbor_list

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base.artifact import ArtifactRunner, initial_opes_state_from_manifest


def infer_cv_size(model: torch.jit.ScriptModule) -> int | None:
    if hasattr(model, "opes_metadata"):
        metadata = getattr(model, "opes_metadata")
        if isinstance(metadata, torch.Tensor) and metadata.numel() >= 2:
            return int(round(float(metadata.reshape(-1)[1].item())))
    if hasattr(model, "cv_dim"):
        try:
            return int(getattr(model, "cv_dim"))
        except (TypeError, ValueError):
            pass
    sizes: list[int] = []
    for _, module in model.named_modules():
        if hasattr(module, "sigma"):
            sigma = getattr(module, "sigma")
            if isinstance(sigma, torch.Tensor):
                sizes.append(int(sigma.numel()))
    return sizes[0] if sizes and len(set(sizes)) == 1 else None


def load_history(path: str | None, cv_size: int, device, dtype):
    if not path:
        return (
            torch.zeros((0, cv_size), device=device, dtype=dtype),
            torch.zeros((0,), device=device, dtype=dtype),
            0,
        )
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] < cv_size + 1:
        raise ValueError(f"history needs {cv_size + 1} columns, got {data.shape[1]}")
    return (
        torch.as_tensor(data[:, 1 : cv_size + 1], device=device, dtype=dtype),
        torch.as_tensor(data[:, 0], device=device, dtype=dtype),
        int(data.shape[0]),
    )


def edges_for(atoms, cutoff: float, device):
    i, j = neighbor_list("ij", atoms, cutoff, self_interaction=False)
    return torch.as_tensor(
        np.column_stack((i, j)).astype(np.int64, copy=False), device=device, dtype=torch.int64
    ).reshape(-1, 2)


def usable_cell(atoms, vacuum: float | None) -> np.ndarray:
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) >= 1.0e-12:
        return cell
    if vacuum is None:
        raise ValueError("singular cell; provide a valid cell or --vacuum-cell")
    span = np.ptp(np.asarray(atoms.positions, dtype=float), axis=0)
    lengths = np.maximum(2.0 * span + 2.0 * vacuum, 2.0 * vacuum)
    cell = np.diag(lengths)
    atoms.set_cell(cell)
    atoms.set_pbc(False)
    return cell


def output_cv(outputs: dict[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
    if "cv_now" in outputs:
        return "cv_now", outputs["cv_now"]
    if "commitor" in outputs:
        return "commitor", outputs["commitor"]
    raise ValueError(f"model returned neither cv_now nor commitor: {sorted(outputs)}")


def decide_level(array: np.ndarray, n_atoms: int, requested: str) -> str:
    if requested != "auto":
        return requested
    if array.ndim >= 2 and array.shape[0] == n_atoms:
        return "atom"
    if array.ndim == 1 and array.size == n_atoms:
        raise ValueError("one-dimensional length-N CV is ambiguous; pass --attach atom or structure")
    return "structure"


def ensure_free(atoms, names: list[str], level: str, overwrite: bool) -> None:
    if overwrite:
        return
    existing = atoms.arrays if level == "atom" else atoms.info
    collisions = [name for name in names if name in existing]
    if collisions:
        raise ValueError("properties already exist: " + ", ".join(collisions))


def attach(atoms, cv: np.ndarray, outputs: dict[str, torch.Tensor], prefix: str, level: str, overwrite: bool):
    scalar_extras: dict[str, float] = {}
    for key in ("status", "bias"):
        if key in outputs:
            value = outputs[key].detach().cpu().reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{key} must be scalar to attach")
            scalar_extras[f"{prefix}_{key}"] = float(value.item())

    if level == "atom":
        if cv.ndim == 1 and cv.shape[0] == len(atoms):
            atom_cv = cv
        elif cv.ndim >= 2 and cv.shape[0] == len(atoms):
            atom_cv = cv
        else:
            raise ValueError(f"atom attachment needs first dimension {len(atoms)}, got {cv.shape}")
        ensure_free(atoms, [prefix], "atom", overwrite)
        atoms.set_array(prefix, np.asarray(atom_cv))
    else:
        flat = cv.reshape(-1)
        names = [f"{prefix}_{i}" for i in range(flat.size)]
        ensure_free(atoms, names, "structure", overwrite)
        for name, value in zip(names, flat):
            atoms.info[name] = float(value)
    ensure_free(atoms, list(scalar_extras), "structure", overwrite)
    atoms.info.update(scalar_extras)


def write_cv_time_plot(csv_path: Path, output: Path) -> None:
    """Render all flattened CV components against frame index without loading the trajectory."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        rows = [[float(value) for value in row] for row in reader]
    if not header or len(header) < 2 or not rows:
        raise ValueError("CV CSV must contain a header and at least one frame")
    values = np.asarray(rows, dtype=float)
    cv_columns = [index for index, name in enumerate(header) if name.startswith("cv_")]
    if not cv_columns:
        raise ValueError("CV CSV contains no cv_* columns")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pygas-matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    for index in cv_columns:
        axis.plot(values[:, 0], values[:, index], lw=1.15, label=header[index])
    axis.set_xlabel("frame")
    axis.set_ylabel("collective variable")
    axis.grid(alpha=0.25)
    if len(cv_columns) <= 12:
        axis.legend(frameon=False, ncol=min(3, len(cv_columns)))
    target = output.with_suffix("") if output.suffix == ".tmp" else output
    target_suffix = target.suffix.lstrip(".")
    fig.savefig(output, format=target_suffix, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("trajectory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--plot", help="Optional CV-time PNG output")
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--cv-size", type=int)
    parser.add_argument("--history")
    parser.add_argument("--kernel-capacity", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--attach", choices=("auto", "structure", "atom"), default="auto")
    parser.add_argument("--prefix", default="pygas_cv")
    parser.add_argument("--index", default=":")
    parser.add_argument("--input-format")
    parser.add_argument("--output-format", default="extxyz")
    parser.add_argument("--vacuum-cell", type=float)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.cutoff <= 0 or not args.prefix:
        raise ValueError("cutoff must be positive and prefix nonempty")
    output = Path(args.output)
    csv_output = Path(args.csv)
    plot_output = Path(args.plot) if args.plot else None
    paths = [output, csv_output]
    if plot_output is not None:
        paths.append(plot_output)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("--output, --csv, and --plot must be different paths")
    for path in paths:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"refusing to overwrite {path}; pass --overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(f".{output.name}.tmp")
    tmp_csv = csv_output.with_name(f".{csv_output.name}.tmp")
    tmp_plot = plot_output.with_name(f".{plot_output.name}.tmp") if plot_output else None
    temporary_paths = [tmp_output, tmp_csv]
    if tmp_plot is not None:
        temporary_paths.append(tmp_plot)
    for path in temporary_paths:
        if path.exists():
            path.unlink()

    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    runner = ArtifactRunner(args.model, device=device)
    model = runner.model
    cv_size = args.cv_size or runner.cv_size or infer_cv_size(model)
    if not cv_size or cv_size < 1:
        raise ValueError("cannot infer cv-size; pass --cv-size")
    is_opes = runner.route == "opes" or hasattr(model, "opes_metadata")
    if is_opes:
        if runner.backend == "aoti":
            opes_state = initial_opes_state_from_manifest(
                runner.manifest,
                args.kernel_capacity,
                device=device,
                dtype=dtype,
            )
        else:
            opes_state = {
                str(key): value
                for key, value in model.initialize_state(args.kernel_capacity).items()
            }
        cv_traj = bias_traj = None
        saved = 0
    else:
        cv_traj, bias_traj, saved = load_history(args.history, cv_size, device, dtype)

    baseline_numbers: tuple[int, ...] | None = None
    expected_flat: int | None = None
    expected_extras: tuple[str, ...] | None = None
    frame_count = 0
    level_used: str | None = None
    csv_handle = None
    try:
        csv_handle = tmp_csv.open("w", encoding="utf-8", newline="")
        writer = csv.writer(csv_handle)
        for frame, atoms in enumerate(iread(args.trajectory, index=args.index, format=args.input_format)):
            numbers = tuple(int(z) for z in atoms.numbers)
            if baseline_numbers is None:
                baseline_numbers = numbers
            elif numbers != baseline_numbers:
                raise ValueError(f"atom count/species/order changed at frame {frame}")
            cell = usable_cell(atoms, args.vacuum_cell)
            inputs = {
                "positions": torch.as_tensor(atoms.positions, device=device, dtype=dtype),
                "cell": torch.as_tensor(cell, device=device, dtype=dtype),
                "side_array": edges_for(atoms, args.cutoff, device),
            }
            if is_opes:
                inputs.update(opes_state)
                inputs["opes_step"] = torch.tensor(frame, device=device, dtype=torch.int64)
            else:
                inputs.update(
                    {
                        "cv_traj": cv_traj,
                        "bias_traj": bias_traj,
                        "saved_cv_nums": torch.tensor(
                            saved, device=device, dtype=torch.int32
                        ),
                    }
                )
            outputs = runner(inputs)
            if is_opes:
                opes_state = {
                    key: outputs[key]
                    for key in (
                        "opes_kernel_centers",
                        "opes_kernel_sigmas",
                        "opes_kernel_heights",
                        "opes_state_scalars",
                        "opes_sigma0",
                        "opes_av_cv",
                        "opes_av_m2",
                        "opes_state_metadata",
                    )
                }
            _, cv_tensor = output_cv(outputs)
            if not bool(torch.isfinite(cv_tensor).all().item()):
                raise ValueError(f"non-finite CV at frame {frame}")
            cv = cv_tensor.detach().cpu().numpy()
            level = decide_level(cv, len(atoms), args.attach)
            if level_used is None:
                level_used = level
            elif level != level_used:
                raise ValueError(f"attachment level changed at frame {frame}")
            attach(atoms, cv, outputs, args.prefix, level, args.overwrite)

            flat = cv.reshape(-1)
            extras = tuple(key for key in ("status", "bias") if key in outputs)
            if expected_flat is None:
                expected_flat = int(flat.size)
                expected_extras = extras
                writer.writerow(["frame", *[f"cv_{i}" for i in range(expected_flat)], *extras])
            elif flat.size != expected_flat or extras != expected_extras:
                raise ValueError(f"output schema changed at frame {frame}")
            row: list[Any] = [frame, *[float(x) for x in flat]]
            row.extend(float(outputs[key].detach().cpu().reshape(()).item()) for key in extras)
            writer.writerow(row)
            write(tmp_output, atoms, format=args.output_format, append=frame_count > 0)
            frame_count += 1
        if frame_count == 0:
            raise ValueError("trajectory selection produced no frames")
        csv_handle.close()
        csv_handle = None
        if tmp_plot is not None:
            write_cv_time_plot(tmp_csv, tmp_plot)
        os.replace(tmp_output, output)
        os.replace(tmp_csv, csv_output)
        if tmp_plot is not None and plot_output is not None:
            os.replace(tmp_plot, plot_output)
    except Exception:
        if csv_handle is not None:
            csv_handle.close()
        for path in temporary_paths:
            if path.exists():
                path.unlink()
        raise

    print(json.dumps({
        "ok": True,
        "frames": frame_count,
        "n_atoms": len(baseline_numbers or ()),
        "cv_values_per_frame": expected_flat,
        "attachment": level_used,
        "trajectory": str(output.resolve()),
        "csv": str(csv_output.resolve()),
        "plot": str(plot_output.resolve()) if plot_output else None,
        "artifact_backend": runner.backend,
    }, indent=2))


if __name__ == "__main__":
    main()
