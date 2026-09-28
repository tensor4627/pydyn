#!/usr/bin/env python3
"""Recover WTMetaD hills from GASCVlog files and diagnose 1D FES convergence."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

cache_root = Path(tempfile.gettempdir()) / "pygas-cvlog-convergence"
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))


KB_EV_PER_K = 8.617343e-5


@dataclass
class ModelParameters:
    module_name: str
    sigma: float
    weight: float
    temperature_k: float
    bias_factor: float
    scale: float
    wall_lower: float | None
    wall_upper: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recover one-dimensional WTMetaD hills from GPUMD GASCVlog files, "
            "reconstruct FES curves, and quantify temporal and replica convergence."
        )
    )
    parser.add_argument("model", type=Path, help="WTMetaD .pt, .pt2, or artifact manifest")
    parser.add_argument("gascfg", type=Path, help="GPUMD GAScfg file")
    parser.add_argument("cvlogs", nargs="+", type=Path, help="One or more GASCVlog files")
    parser.add_argument("--labels", nargs="+", help="Optional labels, one per CVlog")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for all result files")
    parser.add_argument("--bias-name", help="Exact scripted WTMetaD module name")
    parser.add_argument("--grid-min", type=float)
    parser.add_argument("--grid-max", type=float)
    parser.add_argument("--grid-bins", type=int, default=1200)
    parser.add_argument("--burn-fraction", type=float, default=0.10)
    parser.add_argument("--rct-stride", type=int, default=1)
    parser.add_argument("--max-free-energy", type=float, default=5.0)
    return parser.parse_args()


def scalar_tensor(value: Any, name: str) -> float:
    array = np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value, dtype=float).reshape(-1)
    if array.size != 1:
        raise ValueError(f"{name} must contain exactly one value for 1D analysis; got {array.size}.")
    return float(array[0])


def load_model_parameters(model_path: Path, bias_name: str | None) -> ModelParameters:
    from pydyn.sampling.base.analysis import WTMetaDReweighting

    reweighting = WTMetaDReweighting.from_artifact(
        model_path, bias_name=bias_name, device="cpu", dtype=torch.double
    )
    bias = reweighting.bias
    name = getattr(reweighting, "pt_bias_name", "") or "<root>"
    sigma = scalar_tensor(bias.sigma, "sigma")
    weight = scalar_tensor(bias.weight, "weight")
    scale = scalar_tensor(bias.scale, "scale")
    temperature = float(bias.temper)
    gamma = float(bias.bias_factor)
    if sigma <= 0.0 or weight <= 0.0 or temperature <= 0.0 or gamma <= 1.0 or scale == 0.0:
        raise ValueError("WTMetaD requires sigma/weight/temperature > 0, bias_factor > 1, and active scale.")

    wall_lower: float | None = None
    wall_upper: float | None = None
    if model_path.suffix == ".pt":
        model = torch.jit.load(str(model_path), map_location="cpu")
        for _, module in model.named_modules():
            if hasattr(module, "lowerbound") and hasattr(module, "upbound"):
                try:
                    wall_lower = scalar_tensor(module.lowerbound, "wall lowerbound")
                    wall_upper = scalar_tensor(module.upbound, "wall upbound")
                except ValueError:
                    pass
                break
    return ModelParameters(name or "<root>", sigma, weight, temperature, gamma, scale, wall_lower, wall_upper)


def load_flat_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"GAScfg must be a flat mapping: {path}")
    return config


def derive_labels(paths: list[Path], supplied: list[str] | None) -> list[str]:
    if supplied is not None:
        if len(supplied) != len(paths):
            raise ValueError("--labels must contain exactly one label per CVlog.")
        if len(set(supplied)) != len(supplied):
            raise ValueError("Labels must be unique.")
        return supplied
    labels = []
    for path in paths:
        label = path.stem
        for prefix in ("GASCVlog-", "GASCVlog_", "GASCVlog"):
            if label.startswith(prefix):
                label = label[len(prefix) :].lstrip("-_") or path.stem
                break
        labels.append(label)
    if len(set(labels)) != len(labels):
        raise ValueError("Derived labels are not unique; pass --labels.")
    return labels


def load_cvlog(path: Path, cv_size: int) -> np.ndarray:
    data = np.loadtxt(path, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    expected = cv_size + 2
    if data.ndim != 2 or data.shape[1] != expected:
        raise ValueError(f"{path} must have {expected} columns: bias, {cv_size} CV(s), mean force.")
    if data.shape[0] < 2 or not np.isfinite(data).all():
        raise ValueError(f"{path} is empty, too short, or contains non-finite values.")
    return data


def recover_hills(data: np.ndarray, log_to_storage_ratio: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(log_to_storage_ratio, data.shape[0], log_to_storage_ratio, dtype=int)
    if indices.size == 0:
        raise ValueError("CVlog contains no completed hill interval.")
    return indices, data[indices, 0].copy(), data[indices, 1].copy()


def hill_heights(bias: np.ndarray, params: ModelParameters) -> np.ndarray:
    denominator = KB_EV_PER_K * params.temperature_k * (params.bias_factor - 1.0)
    return params.weight * np.exp(-bias / denominator)


def summed_bias(grid: np.ndarray, centers: np.ndarray, heights: np.ndarray, sigma: float) -> np.ndarray:
    result = np.zeros_like(grid)
    chunk = 2048
    for start in range(0, centers.size, chunk):
        stop = min(start + chunk, centers.size)
        delta = (grid[:, None] - centers[None, start:stop]) / sigma
        result += np.sum(heights[None, start:stop] * np.exp(-0.5 * delta * delta), axis=1)
    return result


def sum_hills_fes(
    grid: np.ndarray, centers: np.ndarray, heights: np.ndarray, params: ModelParameters
) -> np.ndarray:
    bias = summed_bias(grid, centers, heights, params.sigma)
    fes = -(params.bias_factor / (params.bias_factor - 1.0)) * bias
    return fes - np.min(fes)


def logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def rct_by_history_count(
    grid: np.ndarray,
    centers: np.ndarray,
    heights: np.ndarray,
    params: ModelParameters,
    stride: int,
) -> np.ndarray:
    if stride < 1:
        raise ValueError("rct_stride must be at least 1.")
    beta = 1.0 / (KB_EV_PER_K * params.temperature_k)
    denominator = params.bias_factor - 1.0
    bias_grid = np.zeros_like(grid)
    rct = np.zeros(centers.size + 1, dtype=float)
    current = 0.0
    for index, (center, height) in enumerate(zip(centers, heights), start=1):
        delta = (grid - center) / params.sigma
        bias_grid += height * np.exp(-0.5 * delta * delta)
        if index % stride == 0 or index == centers.size:
            current = (
                logsumexp((beta * params.bias_factor / denominator) * bias_grid)
                - logsumexp((beta / denominator) * bias_grid)
            ) / beta
        rct[index] = current
    if stride > 1:
        for index in range(1, rct.size):
            if rct[index] == 0.0:
                rct[index] = rct[index - 1]
    return rct


def reweighted_fes(
    data: np.ndarray,
    rct: np.ndarray,
    ratio: int,
    edges: np.ndarray,
    params: ModelParameters,
) -> tuple[np.ndarray, float, np.ndarray]:
    rows = np.arange(data.shape[0], dtype=np.int64)
    history_count = np.maximum(0, (rows - 1) // ratio)
    history_count = np.minimum(history_count, rct.size - 1)
    beta = 1.0 / (KB_EV_PER_K * params.temperature_k)
    log_weights = beta * (data[:, 0] - rct[history_count])
    weights = np.exp(log_weights - np.max(log_weights))
    histogram, _ = np.histogram(data[:, 1], bins=edges, weights=weights)
    total = float(histogram.sum())
    probability = histogram / total if total > 0.0 else histogram
    fes = np.full(histogram.shape, np.inf, dtype=float)
    occupied = probability > 0.0
    fes[occupied] = -(1.0 / beta) * np.log(probability[occupied])
    if occupied.any():
        fes[occupied] -= np.min(fes[occupied])
    ess = float(weights.sum() ** 2 / np.square(weights).sum())
    return fes, ess, log_weights


def phase_validation(
    centers: np.ndarray, recorded_bias: np.ndarray, heights: np.ndarray, sigma: float
) -> dict[str, float | int]:
    base = np.arange(min(50, centers.size), dtype=int)
    spaced = np.linspace(0, centers.size - 1, min(250, centers.size), dtype=int)
    sample = np.unique(np.concatenate((base, spaced)))
    predicted = np.empty(sample.size, dtype=float)
    for position, index in enumerate(sample):
        if index == 0:
            predicted[position] = 0.0
        else:
            delta = (centers[index] - centers[:index]) / sigma
            predicted[position] = float(np.sum(heights[:index] * np.exp(-0.5 * delta * delta)))
    error = predicted - recorded_bias[sample]
    return {
        "sample_count": int(sample.size),
        "rmse_eV": float(np.sqrt(np.mean(error * error))),
        "mae_eV": float(np.mean(np.abs(error))),
        "max_abs_eV": float(np.max(np.abs(error))),
    }


def aligned_error(candidate: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(candidate) & np.isfinite(reference)
    if not valid.any():
        return {"rmse_eV": math.nan, "mae_eV": math.nan, "max_abs_eV": math.nan}
    left = candidate[valid] - np.min(candidate[valid])
    right = reference[valid] - np.min(reference[valid])
    delta = left - right
    return {
        "rmse_eV": float(np.sqrt(np.mean(delta * delta))),
        "mae_eV": float(np.mean(np.abs(delta))),
        "max_abs_eV": float(np.max(np.abs(delta))),
    }


def write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            cleaned = {
                key: "" if isinstance(value, float) and not math.isfinite(value) else value
                for key, value in row.items()
            }
            writer.writerow(cleaned)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def overlap_coefficient(left: np.ndarray, right: np.ndarray, edges: np.ndarray) -> float:
    left_hist, _ = np.histogram(left, bins=edges)
    right_hist, _ = np.histogram(right, bins=edges)
    if left_hist.sum() == 0 or right_hist.sum() == 0:
        return math.nan
    return float(np.minimum(left_hist / left_hist.sum(), right_hist / right_hist.sum()).sum())


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.burn_fraction < 1.0:
        raise ValueError("burn_fraction must be in [0, 1).")
    if args.grid_bins < 20:
        raise ValueError("grid_bins must be at least 20.")

    config = load_flat_config(args.gascfg)
    cv_size = int(config.get("cv_size", 1))
    if cv_size != 1:
        raise ValueError("This convergence script currently supports cv_size: 1 only.")
    log_interval = int(config["cv_log_interval"])
    storage_interval = int(config["cv_storage_interval"])
    if log_interval <= 0 or storage_interval <= 0 or storage_interval % log_interval != 0:
        raise ValueError("cv_storage_interval must be a positive integer multiple of cv_log_interval.")
    ratio = storage_interval // log_interval
    max_hills = int(config.get("max_cv_nums", 0))

    params = load_model_parameters(args.model, args.bias_name)
    labels = derive_labels(args.cvlogs, args.labels)
    datasets = {label: load_cvlog(path, cv_size) for label, path in zip(labels, args.cvlogs)}
    global_cv = np.concatenate([data[:, 1] for data in datasets.values()])
    auto_min = (
        params.wall_lower if params.wall_lower is not None else float(global_cv.min() - 4.0 * params.sigma)
    )
    auto_max = (
        params.wall_upper if params.wall_upper is not None else float(global_cv.max() + 4.0 * params.sigma)
    )
    grid_min = float(args.grid_min if args.grid_min is not None else auto_min)
    grid_max = float(args.grid_max if args.grid_max is not None else auto_max)
    if grid_max <= grid_min:
        raise ValueError("grid_max must be greater than grid_min.")
    edges = np.linspace(grid_min, grid_max, args.grid_bins + 1)
    grid = 0.5 * (edges[:-1] + edges[1:])

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fractions = (0.25, 0.50, 0.75, 1.00)
    analyses: dict[str, dict[str, Any]] = {}
    convergence_rows: list[dict[str, Any]] = []

    for label, path in zip(labels, args.cvlogs):
        data = datasets[label]
        hill_indices, recorded_bias, centers = recover_hills(data, ratio)
        heights = hill_heights(recorded_bias, params)
        phase = phase_validation(centers, recorded_bias, heights, params.sigma)
        recovered = np.column_stack((recorded_bias, centers))
        np.savetxt(
            output / f"GASGaussian-recovered-{label}.txt",
            recovered,
            fmt="%.10e",
            header="#! FIELDS bias cv0\n#! recovered_from " + str(path.resolve()),
            comments="",
        )

        burn_index = min(int(data.shape[0] * args.burn_fraction), data.shape[0] - 1)
        production_cv = data[burn_index:, 1]
        support = np.quantile(production_cv, [0.001, 0.999])
        support_mask = (grid >= support[0]) & (grid <= support[1])
        if not support_mask.any():
            support_mask[np.argmin(np.abs(grid - np.mean(support)))] = True
        final_fes = sum_hills_fes(grid, centers, heights, params)
        final_global_minimum = float(grid[np.argmin(final_fes)])
        prefix_curves: dict[str, np.ndarray] = {}
        for fraction in fractions:
            count = max(1, int(round(centers.size * fraction)))
            curve = sum_hills_fes(grid, centers[:count], heights[:count], params)
            prefix_curves[f"{fraction:.2f}"] = curve
            error = aligned_error(curve, final_fes, support_mask)
            global_error = aligned_error(curve, final_fes, np.ones(grid.shape, dtype=bool))
            minimum = float(grid[support_mask][np.argmin(curve[support_mask])]) if support_mask.any() else math.nan
            global_minimum = float(grid[np.argmin(curve)])
            final_minimum = (
                float(grid[support_mask][np.argmin(final_fes[support_mask])]) if support_mask.any() else math.nan
            )
            convergence_rows.append(
                {
                    "label": label,
                    "fraction": fraction,
                    "hills": count,
                    **error,
                    "global_rmse_eV": global_error["rmse_eV"],
                    "global_mae_eV": global_error["mae_eV"],
                    "global_max_abs_eV": global_error["max_abs_eV"],
                    "minimum_cv": minimum,
                    "minimum_drift_cv": abs(minimum - final_minimum),
                    "global_minimum_cv": global_minimum,
                    "global_minimum_drift_cv": abs(global_minimum - final_global_minimum),
                }
            )

        rct = rct_by_history_count(grid, centers, heights, params, args.rct_stride)
        weighted_fes, ess, log_weights = reweighted_fes(data, rct, ratio, edges, params)
        method_error = aligned_error(weighted_fes, final_fes, support_mask)
        steps = np.arange(data.shape[0], dtype=float) * log_interval
        tail_start = int(0.8 * data.shape[0])
        bias_slope = float(np.polyfit(steps[tail_start:], data[tail_start:, 0], 1)[0] * 1.0e6)
        blocks = np.array_split(production_cv, 4)
        block_stats = [
            {"mean": float(block.mean()), "std": float(block.std()), "count": int(block.size)} for block in blocks
        ]
        tail_height = float(np.median(heights[max(0, int(0.99 * heights.size)) :]))
        last_error = next(
            row for row in convergence_rows if row["label"] == label and row["fraction"] == 0.75
        )
        local_state = (
            "stable"
            if last_error["rmse_eV"] < 0.5 * KB_EV_PER_K * params.temperature_k
            else "marginal"
            if last_error["rmse_eV"] < KB_EV_PER_K * params.temperature_k
            else "changing"
        )
        analyses[label] = {
            "path": str(path.resolve()),
            "rows": int(data.shape[0]),
            "last_md_step": int((data.shape[0] - 1) * log_interval),
            "hill_count": int(centers.size),
            "history_capacity_fraction": float(centers.size / max_hills) if max_hills > 0 else None,
            "cv_min": float(data[:, 1].min()),
            "cv_max": float(data[:, 1].max()),
            "production_support_q0.001_q0.999": support.tolist(),
            "wall_coverage_fraction": float((support[1] - support[0]) / (grid_max - grid_min)),
            "production_cv_mean": float(production_cv.mean()),
            "production_cv_std": float(production_cv.std()),
            "production_blocks": block_stats,
            "bias_final_eV": float(data[-1, 0]),
            "bias_max_eV": float(data[:, 0].max()),
            "bias_tail_slope_eV_per_million_steps": bias_slope,
            "first_hill_height_eV": float(heights[0]),
            "tail_median_hill_height_eV": tail_height,
            "tail_to_first_hill_height_ratio": float(tail_height / heights[0]),
            "phase_validation": phase,
            "reweight_effective_sample_size": ess,
            "reweight_effective_sample_fraction": float(ess / data.shape[0]),
            "sum_hills_vs_reweighted_support": method_error,
            "sum_hills_global_minimum_cv": final_global_minimum,
            "sum_hills_support_minmax_eV": [
                float(np.min(final_fes[support_mask])),
                float(np.max(final_fes[support_mask])),
            ],
            "sum_hills_right_plateau_eV": float(np.mean(final_fes[-max(1, args.grid_bins // 20) :])),
            "local_convergence_state": local_state,
            "grid": grid,
            "support": support,
            "final_fes": final_fes,
            "weighted_fes": weighted_fes,
            "prefix_curves": prefix_curves,
            "heights": heights,
            "hill_indices": hill_indices,
            "log_weights": log_weights,
        }

    pairwise: list[dict[str, Any]] = []
    for left_index, left_label in enumerate(labels):
        for right_label in labels[left_index + 1 :]:
            left = analyses[left_label]
            right = analyses[right_label]
            intersection_low = max(left["support"][0], right["support"][0])
            intersection_high = min(left["support"][1], right["support"][1])
            common = (grid >= intersection_low) & (grid <= intersection_high)
            error = aligned_error(left["final_fes"], right["final_fes"], common)
            left_prod = datasets[left_label][int(datasets[left_label].shape[0] * args.burn_fraction) :, 1]
            right_prod = datasets[right_label][int(datasets[right_label].shape[0] * args.burn_fraction) :, 1]
            pairwise.append(
                {
                    "left": left_label,
                    "right": right_label,
                    "support_overlap_width": max(0.0, float(intersection_high - intersection_low)),
                    "distribution_overlap_coefficient": overlap_coefficient(left_prod, right_prod, edges),
                    **error,
                }
            )

    curve_fields = ["cv"]
    for label in labels:
        curve_fields.extend((f"{label}_sum_hills_eV", f"{label}_reweighted_eV", f"{label}_supported"))
    curve_rows = []
    for index, cv in enumerate(grid):
        row: dict[str, Any] = {"cv": cv}
        for label in labels:
            item = analyses[label]
            row[f"{label}_sum_hills_eV"] = item["final_fes"][index]
            row[f"{label}_reweighted_eV"] = item["weighted_fes"][index]
            row[f"{label}_supported"] = int(item["support"][0] <= cv <= item["support"][1])
        curve_rows.append(row)
    write_csv(output / "fes_curves.csv", curve_fields, curve_rows)
    write_csv(output / "convergence_metrics.csv", convergence_rows[0].keys(), convergence_rows)
    if pairwise:
        write_csv(output / "pairwise_overlap.csv", pairwise[0].keys(), pairwise)

    summary_rows = []
    for label in labels:
        item = analyses[label]
        last = next(row for row in convergence_rows if row["label"] == label and row["fraction"] == 0.75)
        summary_rows.append(
            {
                "label": label,
                "rows": item["rows"],
                "last_md_step": item["last_md_step"],
                "hill_count": item["hill_count"],
                "capacity_fraction": item["history_capacity_fraction"],
                "cv_mean": item["production_cv_mean"],
                "cv_std": item["production_cv_std"],
                "support_low": item["support"][0],
                "support_high": item["support"][1],
                "wall_coverage_fraction": item["wall_coverage_fraction"],
                "sum_hills_minimum_cv": item["sum_hills_global_minimum_cv"],
                "tail_hill_height_eV": item["tail_median_hill_height_eV"],
                "bias_tail_slope_eV_per_million_steps": item["bias_tail_slope_eV_per_million_steps"],
                "last_quarter_rmse_eV": last["rmse_eV"],
                "last_quarter_rmse_kBT": last["rmse_eV"] / (KB_EV_PER_K * params.temperature_k),
                "last_quarter_global_rmse_eV": last["global_rmse_eV"],
                "sum_hills_vs_reweighted_rmse_eV": item["sum_hills_vs_reweighted_support"]["rmse_eV"],
                "sum_hills_vs_reweighted_rmse_kBT": item["sum_hills_vs_reweighted_support"]["rmse_eV"]
                / (KB_EV_PER_K * params.temperature_k),
                "effective_sample_fraction": item["reweight_effective_sample_fraction"],
                "local_state": item["local_convergence_state"],
            }
        )
    write_csv(output / "trajectory_summary.csv", summary_rows[0].keys(), summary_rows)

    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 3.3 * len(labels)), sharex=True, squeeze=False)
    for axis, label in zip(axes[:, 0], labels):
        item = analyses[label]
        for fraction, color in zip(fractions, ("#b8c6db", "#7f9fc9", "#426da9", "#111827")):
            axis.plot(grid, item["prefix_curves"][f"{fraction:.2f}"], color=color, label=f"{fraction:.0%} hills")
        finite = np.isfinite(item["weighted_fes"])
        axis.plot(grid[finite], item["weighted_fes"][finite], color="#d97706", lw=1.0, label="reweighted logs")
        axis.axvspan(item["support"][0], item["support"][1], color="#10b981", alpha=0.12, label="99.8% support")
        axis.set_ylim(0.0, args.max_free_energy)
        axis.set_ylabel(f"{label}\nF (eV)")
        axis.legend(ncol=3, fontsize=8)
        axis.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("collective variable")
    fig.tight_layout()
    fig.savefig(output / "fes_convergence.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for label in labels:
        item = analyses[label]
        axis.plot(grid, item["final_fes"], lw=1.7, label=f"{label} sum-hills")
        axis.axvspan(item["support"][0], item["support"][1], alpha=0.08)
    axis.set_ylim(0.0, args.max_free_energy)
    axis.set_xlabel("collective variable")
    axis.set_ylabel("free energy (eV)")
    axis.set_title("Final sum-hills curves (each shifted to its own minimum; not pooled)")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "fes_replica_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 3.2 * len(labels)), squeeze=False)
    for axis, label in zip(axes[:, 0], labels):
        item = analyses[label]
        support = item["support"]
        margin = max(0.25 * (support[1] - support[0]), 2.0 * (grid[1] - grid[0]))
        zoom = (grid >= support[0] - margin) & (grid <= support[1] + margin)
        direct = item["final_fes"].copy()
        weighted = item["weighted_fes"].copy()
        finite = zoom & np.isfinite(weighted)
        direct_shift = np.min(direct[zoom])
        weighted_shift = np.min(weighted[finite]) if finite.any() else 0.0
        axis.plot(grid[zoom], direct[zoom] - direct_shift, color="#111827", lw=1.8, label="sum-hills")
        if finite.any():
            axis.plot(grid[finite], weighted[finite] - weighted_shift, color="#d97706", lw=1.2, label="reweighted logs")
        axis.axvspan(support[0], support[1], color="#10b981", alpha=0.12, label="99.8% support")
        axis.set_ylabel(f"{label}\nlocal F (eV)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[-1, 0].set_xlabel("collective variable")
    fig.tight_layout()
    fig.savefig(output / "fes_supported_zoom.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    for label in labels:
        data = datasets[label]
        stride = max(1, data.shape[0] // 5000)
        steps = np.arange(data.shape[0]) * log_interval
        axes[0].plot(steps[::stride], data[::stride, 1], lw=0.7, label=label)
        axes[1].plot(steps[::stride], data[::stride, 0], lw=0.7, label=label)
    axes[0].set_ylabel("CV")
    axes[1].set_ylabel("bias (eV)")
    axes[1].set_xlabel("MD step")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "cv_bias_diagnostics.png", dpi=180)
    plt.close(fig)

    array_keys = {"grid", "final_fes", "weighted_fes", "prefix_curves", "heights", "hill_indices", "log_weights"}
    compact_analyses = {}
    for label, item in analyses.items():
        compact_analyses[label] = {key: value for key, value in item.items() if key not in array_keys}
    common_low = max(analyses[label]["support"][0] for label in labels)
    common_high = min(analyses[label]["support"][1] for label in labels)
    summary = {
        "model": str(args.model.resolve()),
        "gascfg": str(args.gascfg.resolve()),
        "model_parameters": asdict(params),
        "cv_log_interval": log_interval,
        "cv_storage_interval": storage_interval,
        "log_to_storage_ratio": ratio,
        "grid": {"min": grid_min, "max": grid_max, "bins": args.grid_bins},
        "burn_fraction": args.burn_fraction,
        "rct_stride": args.rct_stride,
        "all_replica_support_overlap": bool(common_high > common_low),
        "common_support_interval": [common_low, common_high] if common_high > common_low else None,
        "trajectories": compact_analyses,
        "pairwise": pairwise,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(json_safe(summary), handle, ensure_ascii=False, indent=2)

    report = [
        "# WTMetaD 自由能与收敛性报告",
        "",
        f"- 模型温度：{params.temperature_k:g} K；bias factor：{params.bias_factor:g}",
        f"- Gaussian sigma：{params.sigma:.6g}；初始高度：{params.weight:.6g} eV",
        f"- 日志/沉积间隔：{log_interval}/{storage_interval} MD steps；每 {ratio} 条日志恢复一枚 hill",
        f"- 分析网格：[{grid_min:.6g}, {grid_max:.6g}]，{args.grid_bins} bins",
        "",
        "## 分轨迹结果",
        "",
        "|轨迹|hills|生产段 CV 均值±标准差|99.8% 支撑区间|wall 覆盖|sum-hills 极小值|末 25% 局部/全域 RMSE|sum-hills/重加权 RMSE|尾部 hill 高度|时间局部状态|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        report.append(
            f"|{row['label']}|{row['hill_count']}|{row['cv_mean']:.8f} ± {row['cv_std']:.2e}|"
            f"[{row['support_low']:.8f}, {row['support_high']:.8f}]|{row['wall_coverage_fraction']:.2%}|"
            f"{row['sum_hills_minimum_cv']:.8f}|{row['last_quarter_rmse_eV']:.3e} / "
            f"{row['last_quarter_global_rmse_eV']:.3e} eV|"
            f"{row['sum_hills_vs_reweighted_rmse_eV']:.3e} eV|"
            f"{row['tail_hill_height_eV']:.3e} eV|{row['local_state']}|"
        )
    report.extend(["", "## 跨轨迹一致性", ""])
    if common_high > common_low:
        report.append(f"三条生产段共有支撑区间为 [{common_low:.8f}, {common_high:.8f}]。")
    else:
        report.append(
            "三条生产段没有共同 CV 支撑区间；不能用它们互相验证同一条全局 FES，也不能从这些数据确定不同盆地的相对自由能。"
        )
    report.append(
        "只有当这些文件属于相同热力学状态的独立重复时，跨轨迹比较才有物理意义；脚本不会在支撑区间不重叠时强行合并。"
    )
    report.append(
        "三条轨迹的 75%→100% 全 wall 曲线 RMSE 约为 "
        + ", ".join(f"{row['label']}: {row['last_quarter_global_rmse_eV']:.3e} eV" for row in summary_rows)
        + "；未采样区域仍随 hills 累积而变化。"
    )
    report.append(
        "在各自生产支撑区间内，sum-hills 与完整日志重加权的 RMSE 为 "
        + ", ".join(
            f"{row['label']}: {row['sum_hills_vs_reweighted_rmse_eV']:.3e} eV "
            f"({row['sum_hills_vs_reweighted_rmse_kBT']:.2f} kBT)"
            for row in summary_rows
        )
        + "；时间前缀稳定尚未得到独立估计器的一致确认。"
    )
    capacity_warnings = [row for row in summary_rows if row["capacity_fraction"] is not None and row["capacity_fraction"] >= 0.8]
    for row in capacity_warnings:
        remaining_hills = max_hills - row["hill_count"]
        report.append(
            f"轨迹 {row['label']} 已使用 max_cv_nums 的 {row['capacity_fraction']:.2%}；按当前间隔只剩 "
            f"{remaining_hills} hills（约 {remaining_hills * storage_interval} MD steps）。"
        )
    report.extend(
        [
            "",
            "## 方法限制",
            "",
            "主曲线使用恢复 hills 的 WTMetaD direct sum-hills；橙色曲线使用完整 CVlog 的时变 rbias 加权直方图。",
            "局部稳定仅表示单条轨迹已沉积区域的曲线形状变化变小，不等价于跨越全部相关盆地或获得全局收敛。",
        ]
    )
    (output / "convergence_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
