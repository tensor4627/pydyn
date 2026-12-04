"""Reweighting and flooding analysis for the pyGAS/GPU-Sampling OPES ABI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


KB_EV_PER_K = 8.617333262145e-5


@dataclass(frozen=True)
class OPESLog:
    fields: tuple[str, ...]
    data: np.ndarray
    metadata: dict[str, str]

    def column(self, name: str) -> np.ndarray:
        try:
            index = self.fields.index(name)
        except ValueError as exc:
            raise KeyError(f"OPES log has no column {name!r}; fields={self.fields}") from exc
        return self.data[:, index]


@dataclass(frozen=True)
class OPESFESResult:
    axes: tuple[np.ndarray, ...]
    probability: np.ndarray
    free_energy: np.ndarray
    log_weights: np.ndarray
    effective_sample_size: float
    finite_bins: int
    total_bins: int
    block_rmse: np.ndarray


@dataclass(frozen=True)
class OPESFloodingResult:
    source: str
    reached_target: bool
    first_passage_step: int | None
    biased_time: float
    unbiased_time: float
    acceleration_factor: float
    max_bias: float


def read_opes_log(path: str | Path) -> OPESLog:
    """Read a headered GPU-Sampling OPES log.

    The first non-empty header must be ``#! FIELDS ...``.  Additional
    ``#! SET key value`` records are retained as metadata.  Headerless legacy
    GASCV logs are intentionally rejected because their columns cannot encode
    the full OPES diagnostics unambiguously.
    """

    source = Path(path)
    fields: tuple[str, ...] | None = None
    metadata: dict[str, str] = {}
    rows: list[list[float]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#! FIELDS"):
                candidate = tuple(stripped.split()[2:])
                if fields is None:
                    fields = candidate
                elif candidate != fields:
                    raise ValueError(
                        f"OPES log field header changed at {source}:{line_number}: "
                        f"{candidate} != {fields}"
                    )
                continue
            if stripped.startswith("#! SET"):
                parts = stripped.split(maxsplit=3)
                if len(parts) == 4:
                    metadata[parts[2]] = parts[3]
                continue
            if stripped.startswith("#"):
                continue
            if fields is None:
                raise ValueError(
                    f"{source} is not a headered OPES log; expected '#! FIELDS ...' before data"
                )
            row = [float(value) for value in stripped.split()]
            if len(row) != len(fields):
                raise ValueError(
                    f"Expected {len(fields)} values at {source}:{line_number}, got {len(row)}"
                )
            rows.append(row)
    if fields is None:
        raise ValueError(f"No '#! FIELDS' record found in {source}")
    data = np.asarray(rows, dtype=np.float64)
    if data.size == 0:
        data = np.empty((0, len(fields)), dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite values found in {source}")
    return OPESLog(fields=fields, data=data, metadata=metadata)


def _normalised_log_weights(total_bias: np.ndarray, beta: float) -> np.ndarray:
    log_weights = beta * np.asarray(total_bias, dtype=np.float64)
    if log_weights.ndim != 1:
        raise ValueError("total_bias must be one-dimensional")
    if log_weights.size == 0:
        raise ValueError("Cannot reweight an empty OPES trajectory")
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("Non-finite OPES log weights")
    return log_weights - np.max(log_weights)


def _wrap_samples(
    samples: np.ndarray, lower: np.ndarray, upper: np.ndarray, periodic: np.ndarray
) -> np.ndarray:
    result = np.asarray(samples, dtype=np.float64).copy()
    widths = upper - lower
    for dim in range(result.shape[1]):
        if periodic[dim]:
            result[:, dim] = lower[dim] + np.mod(result[:, dim] - lower[dim], widths[dim])
    return result


def _histogram_fes(
    samples: np.ndarray,
    weights: np.ndarray,
    bins: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    kbt: float,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    ranges = [(float(a), float(b)) for a, b in zip(lower, upper)]
    histogram, edges = np.histogramdd(samples, bins=bins.tolist(), range=ranges, weights=weights)
    total = float(np.sum(histogram))
    if total <= 0.0:
        raise ValueError("Weighted OPES histogram has zero mass")
    probability = histogram / total
    free_energy = np.full_like(probability, np.inf)
    positive = probability > 0.0
    free_energy[positive] = -kbt * np.log(probability[positive])
    if np.any(positive):
        free_energy[positive] -= np.min(free_energy[positive])
    axes = tuple(0.5 * (edge[:-1] + edge[1:]) for edge in edges)
    return axes, probability, free_energy


def reweight_opes_fes(
    log: OPESLog,
    *,
    cv_columns: Sequence[str],
    temperature: float,
    bins: Sequence[int],
    lower: Sequence[float],
    upper: Sequence[float],
    periodic: Sequence[bool] | None = None,
    bias_column: str = "bias",
    extra_bias_columns: Sequence[str] = (),
    blocks: int = 4,
) -> OPESFESResult:
    """Reweight an OPES trajectory with the instantaneous total bias.

    Weights are proportional to ``exp(beta * V_total)``.  ``rct``/``c(t)``
    and ``zed`` are diagnostics only and are never accepted as implicit
    reweighting offsets.
    """

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    dimensions = len(cv_columns)
    if dimensions == 0:
        raise ValueError("At least one CV column is required")
    bins_a = np.asarray(bins, dtype=np.int64).reshape(-1)
    lower_a = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper_a = np.asarray(upper, dtype=np.float64).reshape(-1)
    if bins_a.size == 1 and dimensions > 1:
        bins_a = np.repeat(bins_a, dimensions)
    if lower_a.size != dimensions or upper_a.size != dimensions or bins_a.size != dimensions:
        raise ValueError("cv_columns, bins, lower, and upper must have matching dimensions")
    if np.any(bins_a <= 1) or np.any(upper_a <= lower_a):
        raise ValueError("Each FES grid needs bins > 1 and upper > lower")
    if periodic is None:
        periodic_a = np.zeros((dimensions,), dtype=bool)
    else:
        periodic_a = np.asarray(periodic, dtype=bool).reshape(-1)
        if periodic_a.size != dimensions:
            raise ValueError("periodic must match cv_columns")

    samples = np.column_stack([log.column(name) for name in cv_columns])
    samples = _wrap_samples(samples, lower_a, upper_a, periodic_a)
    total_bias = log.column(bias_column).copy()
    for name in extra_bias_columns:
        total_bias += log.column(name)
    kbt = KB_EV_PER_K * float(temperature)
    log_weights = _normalised_log_weights(total_bias, 1.0 / kbt)
    weights = np.exp(log_weights)
    ess = float(np.sum(weights) ** 2 / np.sum(weights * weights))
    axes, probability, free_energy = _histogram_fes(
        samples, weights, bins_a, lower_a, upper_a, kbt
    )

    blocks = int(blocks)
    rmses: list[float] = []
    if blocks > 1:
        for block in range(1, blocks):
            stop = max(1, samples.shape[0] * block // blocks)
            _, _, partial = _histogram_fes(
                samples[:stop], weights[:stop], bins_a, lower_a, upper_a, kbt
            )
            overlap = np.isfinite(partial) & np.isfinite(free_energy)
            rmses.append(
                float(np.sqrt(np.mean((partial[overlap] - free_energy[overlap]) ** 2)))
                if np.any(overlap)
                else float("nan")
            )
    finite_bins = int(np.count_nonzero(np.isfinite(free_energy)))
    return OPESFESResult(
        axes=axes,
        probability=probability,
        free_energy=free_energy,
        log_weights=log_weights,
        effective_sample_size=ess,
        finite_bins=finite_bins,
        total_bins=int(free_energy.size),
        block_rmse=np.asarray(rmses, dtype=np.float64),
    )


def analyze_opes_flooding(
    log: OPESLog,
    *,
    temperature: float,
    time_step: float,
    target_status: int = 1,
    bias_column: str = "bias",
    extra_bias_columns: Sequence[str] = (),
    status_column: str = "status",
    step_column: str = "step",
    source: str = "",
) -> OPESFloodingResult:
    """Compute first-passage time and the OPES-flooding acceleration.

    ``time_step`` is the physical time per MD step, not the interval between
    log rows.  The acceleration integral is evaluated on the actual ``step``
    axis, so regularly and irregularly sampled logs use the same semantics.
    """

    if temperature <= 0.0 or time_step <= 0.0:
        raise ValueError("temperature and time_step must be positive")
    status = np.rint(log.column(status_column)).astype(np.int64)
    steps = np.rint(log.column(step_column)).astype(np.int64)
    if steps.size == 0:
        raise ValueError("Cannot analyze an empty OPES flooding trajectory")
    if np.any(np.diff(steps) <= 0):
        raise ValueError("OPES flooding step values must be strictly increasing")
    hits = np.flatnonzero(status == int(target_status))
    stop = int(hits[0]) + 1 if hits.size else len(status)
    total_bias = log.column(bias_column)[:stop].copy()
    for name in extra_bias_columns:
        total_bias += log.column(name)[:stop]
    beta = 1.0 / (KB_EV_PER_K * float(temperature))
    factors = np.exp(np.clip(beta * total_bias, -700.0, 700.0))
    sample_times = (steps[:stop] - steps[0]).astype(np.float64) * float(time_step)
    biased_time = float(sample_times[-1])
    if factors.size >= 2 and biased_time > 0.0:
        unbiased_time = float(np.trapezoid(factors, x=sample_times))
        acceleration = unbiased_time / biased_time
    else:
        unbiased_time = 0.0
        acceleration = float("nan")
    return OPESFloodingResult(
        source=source,
        reached_target=bool(hits.size),
        first_passage_step=int(steps[hits[0]]) if hits.size else None,
        biased_time=biased_time,
        unbiased_time=unbiased_time,
        acceleration_factor=acceleration,
        max_bias=float(np.max(total_bias)) if total_bias.size else float("nan"),
    )


def save_opes_fes(
    result: OPESFESResult,
    *,
    text_path: str | Path,
    npz_path: str | Path,
    png_path: str | Path | None = None,
    cv_labels: Sequence[str] | None = None,
) -> None:
    text_path = Path(text_path)
    npz_path = Path(npz_path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path is not None:
        png_path = Path(png_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = np.meshgrid(*result.axes, indexing="ij")
    columns = [axis.reshape(-1) for axis in mesh]
    columns.extend((result.probability.reshape(-1), result.free_energy.reshape(-1)))
    header_labels = list(cv_labels or [f"cv_{i}" for i in range(len(result.axes))])
    np.savetxt(
        text_path,
        np.column_stack(columns),
        header=" ".join((*header_labels, "probability", "free_energy_eV")),
    )
    np.savez_compressed(
        npz_path,
        axes=np.asarray(result.axes, dtype=object),
        probability=result.probability,
        free_energy=result.free_energy,
        log_weights=result.log_weights,
        effective_sample_size=result.effective_sample_size,
        block_rmse=result.block_rmse,
    )
    if png_path is None:
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.2, 5.0), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    if len(result.axes) == 1:
        axis.plot(result.axes[0], result.free_energy, lw=1.6)
        axis.set_ylabel("Free energy (eV)")
    elif len(result.axes) == 2:
        finite = np.ma.masked_invalid(result.free_energy.T)
        contour = axis.contourf(result.axes[0], result.axes[1], finite, levels=30)
        figure.colorbar(contour, ax=axis, label="Free energy (eV)")
        axis.set_ylabel((cv_labels or ["cv_0", "cv_1"])[1])
    else:
        figure.clear()
        raise ValueError("PNG rendering supports one- or two-dimensional FES only")
    axis.set_xlabel((cv_labels or ["cv_0"])[0])
    axis.set_title(f"OPES reweighted FES (ESS={result.effective_sample_size:.1f})")
    figure.savefig(png_path, dpi=200)
    figure.clear()


def flooding_summary(results: Iterable[OPESFloodingResult]) -> dict:
    rows = list(results)
    reached = [row for row in rows if row.reached_target]
    times = np.asarray([row.unbiased_time for row in reached], dtype=np.float64)
    return {
        "n_trajectories": len(rows),
        "n_reached": len(reached),
        "success_fraction": len(reached) / len(rows) if rows else float("nan"),
        "mean_unbiased_first_passage_time": float(np.mean(times)) if times.size else None,
        "sem_unbiased_first_passage_time": (
            float(np.std(times, ddof=1) / np.sqrt(times.size)) if times.size > 1 else None
        ),
        "trajectories": [row.__dict__ for row in rows],
    }


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
