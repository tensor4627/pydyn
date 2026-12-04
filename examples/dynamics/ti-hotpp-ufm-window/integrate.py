"""Combine the fixed-lambda windows of run.py into an absolute free energy.

    F_target = F_ideal + dF_reference + dF_coupling

Each path contributes the integral of its own dH/dlambda along its own lambda
grid.  Because every path now runs lambda = 0 (known system) -> lambda = 1 (the
next one), all three terms ADD; see run.py for why the direction matters.

The integrand of every window is an ENSEMBLE AVERAGE <dH/dlambda>_lambda, so
each window must be a separate, independently equilibrated trajectory.  This
script only does the bookkeeping: consistency checks, block averaging, the
quadrature, and the analytic ideal-gas term.

Two quadratures are reported per leg.  The windows sit on a non-uniform grid
(see lambda_grid.py -- their placement is an unverified path-specific heuristic),
so a trapezoid in lambda is only one option; rewriting

    integral_0^1 <U>(lambda) dlambda = integral_0^1 <U(s^2)> 2s ds

and trapezoiding over the resulting s grid is a genuinely different sum of the
same data.  A large disagreement motivates a finer-grid comparison.

Agreement is not a convergence test. Both rules use the SAME nodes, so a steep
region that neither resolves is invisible to their difference. Their difference
is neither a bound nor an error bar. Integrate at a finer nwin and compare.

Units: eV, Angstrom, ps, g/mol.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from lambda_grid import PATH_GRIDS, lambda_grid


# Lambda absorption in the metal unit system: Lambda = h/sqrt(2 pi m kT)
# reduces to a constant over sqrt(m[g/mol] * T[K]) Angstrom.  It is derived from
# h and the unit system rather than copied from any simulation package, and it is
# computed from CODATA constants at import so it cannot drift: a remembered
# 4-digit value differs from this one by 1.2e-4, which is 3.6e-4 kT/atom in F.
try:
    from scipy.constants import atomic_mass, h, k as k_B

    LAMBDA_CONST = float(h / math.sqrt(2 * math.pi * atomic_mass * k_B) * 1e10)
except Exception:  # pragma: no cover - bare interpreter fallback
    LAMBDA_CONST = 17.4582177
KB = 8.617333262145e-5            # eV/K
GPA_PER_EV_A3 = 160.21766208
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
FLOAT_FIELDS = ("volume_A3", "target_temperature_K", "dt_ps")


SERIES_FIELDS = ("step", "time_ps", "lambda", "temperature_K",
                 "potential_energy_eV", "reference_energy_eV",
                 "target_energy_eV", "dH_dlambda_eV")


def read_series(path: Path, path_name: str) -> dict[str, np.ndarray]:
    with path.open() as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        missing = set(SERIES_FIELDS) - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        data = {name: [] for name in SERIES_FIELDS}
        for row in rows:
            if None in row or any(row[name] is None for name in SERIES_FIELDS):
                raise ValueError(f"{path}: malformed TSV row")
            for name in SERIES_FIELDS:
                data[name].append(float(row[name]))
    if not data["step"]:
        raise ValueError(f"{path}: no samples")
    result = {name: np.asarray(values, dtype=np.float64)
              for name, values in data.items()}
    for name, values in result.items():
        if name == "target_energy_eV" and path_name == "reference":
            if not np.all(np.isnan(values)):
                raise ValueError(f"{path}: unused target energy must be NaN")
        elif not np.all(np.isfinite(values)):
            raise ValueError(f"{path}: column {name!r} is not finite")
    return result


def block_mean(values: np.ndarray, blocks: int = 10):
    """Mean and block standard error, conditional on sufficiently long blocks."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("block statistics require at least two samples")
    if blocks < 2:
        raise ValueError("block statistics require at least two nonempty blocks")
    if not np.all(np.isfinite(values)):
        raise ValueError("block statistics require finite samples")
    parts = np.array_split(values, min(blocks, len(values)))
    with np.errstate(over="ignore", invalid="ignore"):
        means = np.asarray([part.mean() for part in parts])
        mean = float(values.mean())
        sem = float(means.std(ddof=1) / math.sqrt(len(means)))
    if not math.isfinite(mean) or not math.isfinite(sem):
        raise ValueError("block mean and standard error must be finite")
    return mean, sem


def trapezoid(lam, values, errors):
    """Trapezoid in lambda plus the s-variable variant, with propagated error.

    The error uses each node's NET trapezoidal weight.  An interior node appears
    in two adjacent trapezoids, but it is one estimate, so its two contributions
    add as coefficients (w_left + w_right) rather than as two independent draws
    in quadrature.
    """
    primary = float(TRAPZ(values, lam))
    step = np.diff(lam)
    weight = np.empty_like(lam)
    weight[0], weight[-1] = step[0] / 2.0, step[-1] / 2.0
    if len(lam) > 2:
        weight[1:-1] = (step[:-1] + step[1:]) / 2.0
    error = float(math.sqrt(np.sum((weight * errors) ** 2)))
    s = np.sqrt(lam)
    alternate = float(TRAPZ(values * 2.0 * s, s))
    return primary, alternate, error


def load_window(outdir: Path, path_name: str, index: int, grid, temperature):
    """One window's metadata, checked against the campaign and its own series."""
    meta_path = outdir / f"{path_name}_win{index}.json"
    data_path = outdir / f"{path_name}_win{index}.tsv"
    if not meta_path.is_file():
        raise ValueError(
            f"{meta_path} does not exist.  Each window writes its metadata only "
            "when it finishes, so this window has not run or is still running."
        )
    meta = json.loads(meta_path.read_text())
    if meta.get("path") != path_name or int(meta.get("window", -1)) != index:
        raise ValueError(f"{meta_path}: path/window do not match its filename")
    if int(meta.get("nwin", -1)) != len(grid) - 1:
        raise ValueError(f"{meta_path}: nwin does not match the requested grid")
    if not math.isclose(float(meta["lambda"]), float(grid[index]),
                        rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"{meta_path}: this window was run at lambda = {float(meta['lambda'])}, "
            f"but this analyser is integrating on a grid that puts window {index} "
            f"at {float(grid[index])}.  Either the directory holds windows from "
            "another campaign, or they were placed by a different grid -- compare "
            "run.py's choice against the one here before trusting any number."
        )
    # The integrand is normalised by kT, so the analysis temperature has to be
    # the one the trajectories were actually run at.  A mismatch rescales the
    # integrand AND the ideal-gas term and is otherwise silent.
    if "target_temperature_K" not in meta:
        raise ValueError(
            f"{meta_path}: missing target_temperature_K; rerun the window with "
            "the current run.py"
        )
    if not math.isclose(float(meta["target_temperature_K"]), temperature,
                        rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"{meta_path}: the window ran at {meta['target_temperature_K']} K but "
            f"analysis requests {temperature} K"
        )
    if "known_end" not in meta:
        raise ValueError(
            f"{meta_path}: missing known_end, so the sign this window contributes "
            "to F_target is unknown; rerun the window with the current run.py"
        )
    if "mass_amu" not in meta:
        raise ValueError(
            f"{meta_path}: missing mass_amu, so the ideal-gas term cannot be "
            "checked against the mass that was actually simulated"
        )

    known_end = meta["known_end"]
    if known_end not in ("lambda0", "lambda1"):
        raise ValueError(f"{meta_path}: invalid known_end {known_end!r}")
    series = read_series(data_path, path_name)
    steps = series["step"]
    # The observer fires on `step_count % interval == 0` and the step counter runs
    # straight through equilibration, so the count is the number of multiples of
    # `sample_every` in (equilibrate, equilibrate + production] -- which equals
    # production_steps // sample_every only when equilibrate_steps happens to be a
    # multiple of sample_every.  Assuming it always does rejects complete runs.
    equilibrate = int(meta["equilibrate_steps"])
    every = int(meta["sample_every"])
    production = int(meta["production_steps"])
    if equilibrate < 0 or every < 1 or production < 1:
        raise ValueError(f"{meta_path}: invalid sampling cadence")
    expected_steps = np.arange((equilibrate // every + 1) * every,
                               equilibrate + production + 1, every)
    if len(steps) != len(expected_steps):
        raise ValueError(
            f"{data_path}: {len(steps)} samples, expected {len(expected_steps)}; the series "
            "is truncated or was sampled on a different cadence"
        )
    if not np.array_equal(steps, expected_steps):
        raise ValueError(f"{data_path}: sample steps do not match the production interval")
    lam = float(grid[index])
    if not np.allclose(series["lambda"], lam, rtol=0, atol=1e-9):
        raise ValueError(f"{data_path}: sampled lambda disagrees with metadata")
    if not np.allclose(series["time_ps"], steps * float(meta["dt_ps"]),
                       rtol=1e-9, atol=1e-12):
        raise ValueError(f"{data_path}: sample times disagree with step and dt")

    reference = series["reference_energy_eV"]
    target = series["target_energy_eV"]
    if path_name == "reference":
        weight = lam if known_end == "lambda0" else 1.0 - lam
        expected_energy = weight * reference
        expected_derivative = reference if known_end == "lambda0" else -reference
    else:
        target_weight = lam if known_end == "lambda0" else 1.0 - lam
        expected_energy = (1.0 - target_weight) * reference + target_weight * target
        expected_derivative = (target - reference if known_end == "lambda0"
                               else reference - target)
    for name, expected in (("potential_energy_eV", expected_energy),
                           ("dH_dlambda_eV", expected_derivative)):
        if not np.allclose(series[name], expected, rtol=1e-10, atol=1e-10):
            raise ValueError(f"{data_path}: {name} disagrees with component energies")
    return meta, series["dH_dlambda_eV"]


def check_consistency(metas):
    """One fingerprint for the whole campaign.

    Windows from different systems must never be integrated together, and the
    quantities that define 'the same system' are checked here rather than
    assumed: atom count, cell, prescribed temperature, reference parameters and
    the run cadence.
    """
    reference = None
    seeds = set()
    for key, meta in metas.items():
        seed = int(meta["seed"])
        if not 0 <= seed < 2**32 or seed in seeds:
            raise ValueError(f"window {key} has an invalid or duplicate random seed")
        seeds.add(seed)
        fingerprint = {
            "atoms": int(meta["atoms"]),
            "volume_A3": float(meta["volume_A3"]),
            "mass_amu": float(meta["mass_amu"]),
            "structure_sha256": meta["structure_sha256"],
            "target_model_sha256": meta["target_model_sha256"],
            "target_temperature_K": float(meta["target_temperature_K"]),
            # `known_end` is deliberately NOT part of this fingerprint: it is a
            # property of a path, not of the system, and the two paths are free
            # to run in opposite directions.  It is required to be uniform
            # WITHIN a path, which is checked where the sign is derived.
            "reference": {name: float(value)
                          for name, value in meta["reference"].items()},
            "equilibrate_steps": int(meta["equilibrate_steps"]),
            "production_steps": int(meta["production_steps"]),
            "sample_every": int(meta["sample_every"]),
            "dt_ps": float(meta["dt_ps"]),
        }
        if reference is None:
            reference, source = fingerprint, key
            continue
        for name, value in fingerprint.items():
            expected = reference[name]
            if name in FLOAT_FIELDS:
                same = math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
            elif name == "reference":
                same = (value.keys() == expected.keys() and
                        all(math.isclose(value[k], expected[k], rel_tol=1e-12,
                                         abs_tol=1e-12) for k in value))
            else:
                same = value == expected
            if not same:
                raise ValueError(
                    f"window {key} disagrees with window {source} on {name}: "
                    f"{expected!r} vs {value!r}.  Refusing to integrate windows "
                    "from different systems."
                )
    return reference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outdir", type=Path,
                       help="directory written by run.py")
    parser.add_argument("--nwin", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=2000.0,
                       help="prescribed ensemble temperature; kT is the "
                            "ensemble's, not each sample's instantaneous value")
    parser.add_argument("--mass", type=float, default=1.008,
                       help="atomic mass in g/mol, for the ideal-gas term")
    parser.add_argument("--blocks", type=int, default=10)
    args = parser.parse_args()
    if args.nwin < 1:
        parser.error("--nwin must be positive")
    if args.blocks < 2:
        parser.error("--blocks must be at least 2; a single block has no spread")
    for name in ("temperature", "mass"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name} must be positive and finite")

    # Must match what run.py placed the windows on; the per-window check in
    # load_window is what makes a mismatch an error rather than a silent
    # reweighting of samples onto nodes they were never drawn at.  The two legs
    # are on different grids, so the choice is per path, read from the one place
    # run.py reads it too.
    grids = {name: np.asarray(lambda_grid(choice, args.nwin))
             for name, choice in PATH_GRIDS.items()}
    kT = KB * args.temperature

    metas, values, errors = {}, {}, {}
    for path_name in ("reference", "coupling"):
        for index in range(args.nwin + 1):
            meta, derivative = load_window(args.outdir, path_name, index,
                                           grids[path_name], args.temperature)
            metas[path_name, index] = meta
            integrand = derivative / int(meta["atoms"]) / kT
            try:
                mean, sem = block_mean(integrand, args.blocks)
            except ValueError as exc:
                raise ValueError(f"{path_name}_win{index}: {exc}") from exc
            values[path_name, index], errors[path_name, index] = mean, sem

    fingerprint = check_consistency(metas)
    atoms = fingerprint["atoms"]
    volume_per_atom = fingerprint["volume_A3"] / atoms
    mass = fingerprint["mass_amu"]
    if not math.isclose(mass, args.mass, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(
            f"the windows simulated mass {mass} g/mol but --mass asks for "
            f"{args.mass}; the ideal-gas term would describe a different gas"
        )

    # One table per leg: the two are on different grids, so a shared lambda
    # column would be wrong for at least one of them.
    for path_name in ("reference", "coupling"):
        grid = grids[path_name]
        print(f"\n{path_name} leg on the {PATH_GRIDS[path_name]!r} grid"
              f"   (dH/dlambda in kT/atom)")
        for index in range(args.nwin + 1):
            print(f"  {grid[index]:7.3f}"
                  f"{values[path_name, index]:>13.4f} "
                  f"+/-{errors[path_name, index]:<8.4f}")

    summary = {}
    for path_name in ("reference", "coupling"):
        series = np.asarray([values[path_name, i] for i in range(args.nwin + 1)])
        spreads = np.asarray([errors[path_name, i] for i in range(args.nwin + 1)])
        summary[path_name] = trapezoid(grids[path_name], series, spreads)

    # Each path contributes with a sign that comes from the direction it
    # actually ran, recorded per window -- never assumed.  A path whose known
    # free-energy endpoint is at lambda = 0 runs known -> unknown and adds; one
    # whose known end is at lambda = 1 runs unknown -> known and subtracts.  The
    # sign sits outside both integrals, so no quadrature or endpoint check can
    # see it.
    signs = {}
    for path_name in ("reference", "coupling"):
        ends = {meta["known_end"] for (name, _), meta in metas.items()
                if name == path_name}
        if len(ends) != 1:
            raise ValueError(
                f"path {path_name!r} mixes directions across windows: {sorted(ends)}"
            )
        signs[path_name] = 1.0 if ends.pop() == "lambda0" else -1.0

    # Ideal gas at the same density and temperature: the analytic endpoint of
    # the reference path.  F = -kT ln Z / N with the thermal wavelength
    # Lambda = h / sqrt(2 pi m kT).  This is the thermodynamic-limit Stirling
    # form; the exact finite-N correction is evaluated with lgamma below.
    rho = 1.0 / volume_per_atom
    thermal_wavelength = LAMBDA_CONST / math.sqrt(mass * args.temperature)
    f_ideal = math.log(rho) - 1.0 + 3.0 * math.log(thermal_wavelength)
    finite_n_shift = (math.lgamma(atoms + 1) / atoms
                      - math.log(atoms) + 1.0)

    total = f_ideal + sum(signs[name] * summary[name][0]
                          for name in ("reference", "coupling"))
    spread = math.hypot(summary["reference"][2], summary["coupling"][2])
    quadrature = abs(summary["reference"][0] - summary["reference"][1]) + \
                 abs(summary["coupling"][0] - summary["coupling"][1])

    print(f"\nT = {args.temperature:.1f} K prescribed; mass = {mass} g/mol; "
          f"{atoms} atoms, v = {volume_per_atom:.6f} A^3/atom")
    print(f"Lambda = {thermal_wavelength:.6f} A; the ideal-gas term is the "
          f"thermodynamic-limit Stirling form, which omits the exact finite-N correction "
          f"+{finite_n_shift:.6f} kT/atom (+{finite_n_shift * kT:.6f} eV/atom)")
    print(f"{'':>16}{'kT/atom':>12}{'stderr':>10}{'s-variable':>13}{'eV/atom':>12}")
    for path_name in ("reference", "coupling"):
        primary, alternate, error = summary[path_name]
        marker = "+" if signs[path_name] > 0 else "-"
        print(f"{'dF_' + path_name:>16}{primary:>12.3f}{error:>10.3f}"
              f"{alternate:>13.3f}{primary * kT:>12.4f}   (sign {marker})")
    print(f"{'F_ideal':>16}{f_ideal:>12.3f}{'':>10}{'':>13}{f_ideal * kT:>12.4f}")
    print(f"{'F_target':>16}{total:>12.3f}{spread:>10.3f}{'':>13}{total * kT:>12.4f}")
    print(f"\nThe two quadratures differ by {quadrature:.3f} kT/atom; the "
          f"block standard error estimate is {spread:.3f}. Neither number "
          "bounds the integration error; compare a finer lambda grid and "
          "longer blocks.")
    print("This is a demonstration of the bookkeeping, not a converged "
          "free-energy calculation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
