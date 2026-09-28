#!/usr/bin/env python3
"""Compare matched 2D GPU-Sampling/pyGAS and PLUMED OPES trajectories."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT.parents[1] if ROOT.name == "sampling" and ROOT.parent.name == "pydyn" else ROOT))

from pydyn.sampling.base.opes_analysis import (  # noqa: E402
    KB_EV_PER_K,
    read_opes_log,
    reweight_opes_fes,
    save_opes_fes,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("gpu_log", type=Path)
    result.add_argument("plumed_log", type=Path)
    result.add_argument("output_dir", type=Path)
    result.add_argument("--temperature", type=float, default=300.0)
    result.add_argument("--bins", type=int, nargs=2, default=(72, 72))
    result.add_argument("--lower", type=float, nargs=2, default=(-math.pi, -math.pi))
    result.add_argument("--upper", type=float, nargs=2, default=(math.pi, math.pi))
    result.add_argument("--gpu-cv", nargs=2, default=("cv_0", "cv_1"))
    result.add_argument("--gpu-bias", default="bias")
    result.add_argument("--plumed-cv", nargs=2, default=("phi", "psi"))
    result.add_argument("--plumed-bias", default="opes.bias")
    result.add_argument("--blocks", type=int, default=8)
    return result


def basin_mask(phi: np.ndarray, psi: np.ndarray, name: str) -> np.ndarray:
    if name == "source":
        return (phi >= -2.2) & (phi <= -0.5) & (psi >= 0.0) & (psi <= 2.2)
    if name == "target":
        return (phi >= 0.5) & (phi <= 2.2) & (psi >= -2.2) & (psi <= 0.2)
    raise KeyError(name)


def basin_delta_f(probability: np.ndarray, axes: tuple[np.ndarray, ...], kbt: float) -> float:
    phi, psi = np.meshgrid(axes[0], axes[1], indexing="ij")
    source = float(np.sum(probability[basin_mask(phi, psi, "source")]))
    target = float(np.sum(probability[basin_mask(phi, psi, "target")]))
    if source <= 0.0 or target <= 0.0:
        return float("nan")
    return -kbt * math.log(target / source)


def main() -> None:
    args = parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "temperature": args.temperature,
        "bins": args.bins,
        "lower": args.lower,
        "upper": args.upper,
        "periodic": (True, True),
        "blocks": args.blocks,
    }
    gpu_log = read_opes_log(args.gpu_log)
    plumed_log = read_opes_log(args.plumed_log)
    gpu = reweight_opes_fes(
        gpu_log,
        cv_columns=args.gpu_cv,
        bias_column=args.gpu_bias,
        **common,
    )
    plumed = reweight_opes_fes(
        plumed_log,
        cv_columns=args.plumed_cv,
        bias_column=args.plumed_bias,
        **common,
    )
    save_opes_fes(
        gpu,
        text_path=args.output_dir / "gpu_opes_fes.txt",
        npz_path=args.output_dir / "gpu_opes_fes.npz",
        png_path=args.output_dir / "gpu_opes_fes.png",
        cv_labels=("phi", "psi"),
    )
    save_opes_fes(
        plumed,
        text_path=args.output_dir / "plumed_opes_fes.txt",
        npz_path=args.output_dir / "plumed_opes_fes.npz",
        png_path=args.output_dir / "plumed_opes_fes.png",
        cv_labels=("phi", "psi"),
    )

    overlap = np.isfinite(gpu.free_energy) & np.isfinite(plumed.free_energy)
    if not np.any(overlap):
        raise ValueError("The two FES grids have no finite overlap")
    alignment = float(np.mean(gpu.free_energy[overlap] - plumed.free_energy[overlap]))
    aligned_gpu = gpu.free_energy.copy()
    aligned_gpu[np.isfinite(aligned_gpu)] -= alignment
    # Leave bins without common support undefined. Subtracting the full
    # arrays would evaluate ``inf - inf`` outside the overlap and emit a
    # misleading RuntimeWarning even though those bins are never scored.
    difference = np.full_like(aligned_gpu, np.nan)
    difference[overlap] = aligned_gpu[overlap] - plumed.free_energy[overlap]
    errors = difference[overlap]
    correlation = float(
        np.corrcoef(aligned_gpu[overlap], plumed.free_energy[overlap])[0, 1]
    ) if np.count_nonzero(overlap) > 1 else float("nan")

    # Probability-space metrics use the full common grid, including bins that
    # were visited by only one trajectory.  FES errors below remain restricted
    # to finite overlap because log(0) is undefined.
    p = gpu.probability.reshape(-1)
    q = plumed.probability.reshape(-1)
    p = p / np.sum(p)
    q = q / np.sum(q)
    midpoint = 0.5 * (p + q)
    positive_p = p > 0.0
    positive_q = q > 0.0
    js = 0.5 * float(np.sum(p[positive_p] * np.log(p[positive_p] / midpoint[positive_p])))
    js += 0.5 * float(np.sum(q[positive_q] * np.log(q[positive_q] / midpoint[positive_q])))
    total_variation = 0.5 * float(np.sum(np.abs(p - q)))
    low_fes_overlap = overlap & (gpu.free_energy <= 0.25) & (plumed.free_energy <= 0.25)
    low_fes_errors = difference[low_fes_overlap]
    kbt = KB_EV_PER_K * args.temperature
    metrics = {
        "gpu_samples": int(gpu.log_weights.size),
        "plumed_samples": int(plumed.log_weights.size),
        "gpu_ess": gpu.effective_sample_size,
        "plumed_ess": plumed.effective_sample_size,
        "gpu_finite_bins": gpu.finite_bins,
        "plumed_finite_bins": plumed.finite_bins,
        "total_bins": gpu.total_bins,
        "overlap_bins": int(np.count_nonzero(overlap)),
        "alignment_gpu_minus_plumed_eV": alignment,
        "overlap_rmse_eV": float(np.sqrt(np.mean(errors * errors))),
        "overlap_mae_eV": float(np.mean(np.abs(errors))),
        "overlap_max_abs_eV": float(np.max(np.abs(errors))),
        "overlap_pearson": correlation,
        "low_fes_threshold_eV": 0.25,
        "low_fes_overlap_bins": int(np.count_nonzero(low_fes_overlap)),
        "low_fes_overlap_rmse_eV": (
            float(np.sqrt(np.mean(low_fes_errors * low_fes_errors)))
            if low_fes_errors.size else float("nan")
        ),
        "full_grid_jensen_shannon_nats": js,
        "full_grid_total_variation": total_variation,
        "gpu_final_nker": float(gpu_log.column("nker")[-1]),
        "plumed_final_nker": float(plumed_log.column("opes.nker")[-1]),
        "gpu_final_zed": float(gpu_log.column("zed")[-1]),
        "plumed_final_zed": float(plumed_log.column("opes.zed")[-1]),
        "gpu_final_neff": float(gpu_log.column("neff")[-1]),
        "plumed_final_neff": float(plumed_log.column("opes.neff")[-1]),
        "gpu_target_minus_source_deltaF_eV": basin_delta_f(gpu.probability, gpu.axes, kbt),
        "plumed_target_minus_source_deltaF_eV": basin_delta_f(
            plumed.probability, plumed.axes, kbt
        ),
        "gpu_block_rmse_eV": gpu.block_rmse.tolist(),
        "plumed_block_rmse_eV": plumed.block_rmse.tolist(),
        "weighting": "exp(beta * instantaneous OPES bias); rct is not used",
    }
    (args.output_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    mesh = np.meshgrid(*gpu.axes, indexing="ij")
    np.savetxt(
        args.output_dir / "fes_difference.txt",
        np.column_stack(
            (mesh[0].reshape(-1), mesh[1].reshape(-1), difference.reshape(-1))
        ),
        header="phi psi pygas_minus_plumed_eV",
    )
    np.savetxt(
        args.output_dir / "gpu_diagnostics.txt",
        np.column_stack(
            (
                gpu_log.column("step"),
                gpu_log.column("nker"),
                gpu_log.column("zed"),
                gpu_log.column("neff"),
                gpu_log.column("bias"),
            )
        ),
        header="step nker zed neff bias_eV",
    )
    np.savetxt(
        args.output_dir / "plumed_diagnostics.txt",
        np.column_stack(
            (
                plumed_log.column("time"),
                plumed_log.column("opes.nker"),
                plumed_log.column("opes.zed"),
                plumed_log.column("opes.neff"),
                plumed_log.column("opes.bias"),
            )
        ),
        header="step nker zed neff bias_eV",
    )

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.8), constrained_layout=True)
    finite_values = np.concatenate(
        (gpu.free_energy[np.isfinite(gpu.free_energy)], plumed.free_energy[np.isfinite(plumed.free_energy)])
    )
    levels = np.linspace(0.0, float(np.percentile(finite_values, 95)), 26)
    for axis, fes, title in (
        (axes[0, 0], gpu.free_energy, "pyGAS + GPU-Sampling OPES"),
        (axes[0, 1], plumed.free_energy, "LAMMPS + PLUMED OPES"),
    ):
        contour = axis.contourf(gpu.axes[0], gpu.axes[1], np.ma.masked_invalid(fes.T), levels=levels)
        figure.colorbar(contour, ax=axis, label="Free energy (eV)")
        axis.set_title(title)
        axis.set_xlabel("phi (rad)")
        axis.set_ylabel("psi (rad)")
    diff_limit = float(np.nanpercentile(np.abs(difference[overlap]), 95))
    diff_limit = max(diff_limit, 1.0e-6)
    contour = axes[1, 0].contourf(
        gpu.axes[0],
        gpu.axes[1],
        np.ma.masked_invalid(difference.T),
        levels=np.linspace(-diff_limit, diff_limit, 25),
        cmap="coolwarm",
    )
    figure.colorbar(contour, ax=axes[1, 0], label="pyGAS - PLUMED (eV)")
    axes[1, 0].set_title(f"Aligned difference; RMSE={metrics['overlap_rmse_eV']:.4f} eV")
    axes[1, 0].set_xlabel("phi (rad)")
    axes[1, 0].set_ylabel("psi (rad)")
    x_gpu = np.arange(1, gpu.block_rmse.size + 1) / args.blocks
    x_plumed = np.arange(1, plumed.block_rmse.size + 1) / args.blocks
    axes[1, 1].plot(x_gpu, gpu.block_rmse, marker="o", label="pyGAS")
    axes[1, 1].plot(x_plumed, plumed.block_rmse, marker="s", label="PLUMED")
    axes[1, 1].set_xlabel("Trajectory fraction")
    axes[1, 1].set_ylabel("RMSE to own final FES (eV)")
    axes[1, 1].set_title("Block convergence")
    axes[1, 1].legend()
    figure.savefig(args.output_dir / "opes_plumed_comparison.png", dpi=220)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    axes[0].plot(gpu_log.column("step"), gpu_log.column("nker"), label="pyGAS")
    axes[0].plot(
        plumed_log.column("time"), plumed_log.column("opes.nker"), label="PLUMED"
    )
    axes[0].set_xlabel("MD step")
    axes[0].set_ylabel("Compressed kernels")
    axes[0].set_title("Kernel compression growth")
    axes[0].legend()
    axes[1].plot(gpu_log.column("step"), gpu_log.column("zed"), label="pyGAS")
    axes[1].plot(
        plumed_log.column("time"), plumed_log.column("opes.zed"), label="PLUMED"
    )
    axes[1].set_xlabel("MD step")
    axes[1].set_ylabel("zed")
    axes[1].set_yscale("log")
    axes[1].set_title("Normalization diagnostic")
    axes[1].legend()
    figure.savefig(args.output_dir / "kernel_normalization_diagnostics.png", dpi=220)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
