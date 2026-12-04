"""One fixed-lambda window of a two-path thermodynamic integration.

Molecular dynamics samples a Hamiltonian, not a partition function, so an
absolute free energy cannot be measured directly.  Thermodynamic integration
connects the system of interest to one whose free energy is known and integrates
the derivative of the Hamiltonian along the artificial path between them:

    dF = integral_0^1 <dH/dlambda>_lambda dlambda

This script runs ONE window of that integral, at a fixed lambda, in its own
process.  A complete calculation runs every lambda separately and combines the
windows with ``integrate.py``.  There are two paths:

    reference path   H = K + lambda * U_ref
                     ideal gas -> reference fluid
                     dH/dlambda = U_ref

    coupling path    H = K + (1 - lambda) * U_ref + lambda * U_target
                     reference fluid -> target system
                     dH/dlambda = U_target - U_ref

Each path starts at lambda = 0 on a system whose free energy is known and ends
at lambda = 1 on the next one, so the two contributions ADD:

    F_target = F_ideal + dF_reference + dF_coupling

At lambda = 0 and lambda = 1 the integrand is still evaluated for the component
whose weight is zero.  That is deliberate, not waste: the derivative at the
endpoints is exactly the observable the neighbouring weight removes.

The reversed convention -- coupling path running target -> reference -- is
equally valid physics and gives the same number, but it turns the last term
into a SUBTRACTION.  That sign sits outside both integrals, so no internal
consistency check can see it; picking the direction where every term adds
removes the trap.

Units are eV, Angstrom, ps and atomic mass units throughout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import cupy as cp
import numpy as np
from ase.io import read

from lambda_grid import PATH_GRIDS, lambda_at

from pydyn import (
    ForceEvaluator,
    LinearCombinationForceModel,
    OptimizedMiaoForceModel,
    State,
    UFMForceModel,
    UFMParameter,
)
from pydyn.constants import Constants
from pydyn.context import SimulationContext
from pydyn.dynamics import MaxwellBoltzmannDistribution, NVTNoseHoover, Simulation
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from pydyn.observers import Observer


EXAMPLE_DIR = Path(__file__).resolve().parent
STRUCTURE_FILE = EXAMPLE_DIR / "hydrogen216.lammps-data"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_seed(base_seed, path, window):
    key = f"pydyn-ti-v1:{base_seed}:{path}:{window}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")

# The reference fluid.  sigma and the cutoff are chosen for this cell: a
# periodic half neighbour list needs the box edge to exceed twice the neighbour
# radius plus the skin, and this cell is 9.00 A.  epsilon follows the scaled-UF
# convention epsilon = p k_B T.
SIGMA = 0.95
CUTOFF = 3.8
SKIN = 0.5
P = 100.0
TEMPERATURE = 2000.0
DT = 0.0002
T_TAU = 0.05


class WindowLogger(Observer):
    """Write one row per sample: the raw components and dH/dlambda."""

    def __init__(self, filename, model, path, lam, interval):
        super().__init__(interval)
        self.filename, self.model = Path(filename), model
        self.path, self.lam = path, lam
        self.handle = self.writer = None

    def initialize(self):
        super().initialize()
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.filename.open("x", newline="")
        self.writer = csv.DictWriter(
            self.handle, delimiter="\t",
            fieldnames=["step", "time_ps", "lambda", "temperature_K",
                        "potential_energy_eV", "reference_energy_eV",
                        "target_energy_eV", "dH_dlambda_eV"])
        self.writer.writeheader()

    def observe(self, sim):
        energy = float(self.model.results[POTENTIAL_ENERGY])
        reference = float(self.model.component_result("reference", POTENTIAL_ENERGY))
        if "target" in self.model.components:
            target = float(self.model.component_result("target", POTENTIAL_ENERGY))
            integrand = target - reference
        else:
            target, integrand = float("nan"), reference
        self.writer.writerow({
            "step": sim.step_count,
            "time_ps": f"{sim.time:.10g}",
            "lambda": f"{self.lam:.10g}",
            "temperature_K": f"{float(sim.conditions.get_temperature(sim.state)):.12g}",
            "potential_energy_eV": f"{energy:.16e}",
            "reference_energy_eV": f"{reference:.16e}",
            "target_energy_eV": f"{target:.16e}",
            "dH_dlambda_eV": f"{integrand:.16e}",
        })
        self.handle.flush()

    def finalize(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = self.writer = None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", choices=("reference", "coupling"), required=True,
                        help="reference: ideal gas -> reference fluid. "
                             "coupling: reference fluid -> target.")
    parser.add_argument("--window", type=int, required=True,
                        help="index into the lambda grid, 0..nwin")
    parser.add_argument("--nwin", type=int, default=5,
                        help="how many panels to divide [0, 1] into.  Where the "
                             "nodes land is a separate path-specific heuristic -- see "
                             "lambda_grid.py")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--p", type=float, default=P,
                        help="dimensionless UFM softness; epsilon = p k_B T")
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--cutoff", type=float, default=CUTOFF)
    parser.add_argument("--skin", type=float, default=SKIN)
    parser.add_argument("--prepare-steps", type=int, default=400,
                        help="reference-only steps that fluidise the starting "
                             "lattice before the target is switched on")
    parser.add_argument("--equilibrate-steps", type=int, default=400)
    parser.add_argument("--production-steps", type=int, default=800)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--t-tau", type=float, default=T_TAU)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
    parser.add_argument("--model-file", type=Path, required=True,
                        help="eager H--He HotPP checkpoint; keep model weights outside Git")
    args = parser.parse_args()

    if args.nwin < 1 or not 0 <= args.window <= args.nwin:
        parser.error("--window must be between 0 and --nwin")
    for name in ("temperature", "p", "sigma", "cutoff", "skin", "dt", "t_tau"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in ("prepare_steps", "equilibrate_steps", "production_steps"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must not be negative")
    if args.production_steps < 1 or args.sample_every < 1:
        parser.error("--production-steps and --sample-every must be positive")
    if not args.model_file.is_file():
        parser.error(f"--model-file does not exist: {args.model_file}")
    return args


def reference_model(args):
    """A repulsive reference fluid with continuous energy at the cutoff."""
    return UFMForceModel(None, {(1, 1): UFMParameter.scaled(
        p=args.p, temperature=args.temperature,
        sigma=args.sigma, cutoff=args.cutoff, shifted=True)})


def target_model(args):
    """The system of interest.

    ``OptimizedMiaoForceModel`` is HotPP's compiled CUDA-Graph runtime, which
    needs an EAGER model file (``outDir/best.pt``), not the frozen TorchScript
    archive that ``MiaoForceModel`` consumes.  All three properties are
    captured up front for the window energy observer and optional pressure
    diagnostics. Force-only requests retain component energy explicitly.
    """
    return OptimizedMiaoForceModel(
        None, model_file=str(args.model_file),
        runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL),
    )


def build_window(args, lam):
    """The model for one fixed lambda, plus the ensemble that drives it."""
    reference = reference_model(args)
    if args.path == "reference":
        SharedNeighborList.bind({"reference": reference}, skin=args.skin)
        mixed = LinearCombinationForceModel({"reference": reference},
                                            {"reference": lam},
                                            retain_component_energy=True)
        return mixed

    target = target_model(args)
    SharedNeighborList.bind({"target": target, "reference": reference},
                            skin=args.skin)
    # lambda = 0 is the reference, lambda = 1 the target: every contribution to
    # F_target is then additive.
    mixed = LinearCombinationForceModel(
        {"target": target, "reference": reference},
        {"target": lam, "reference": 1.0 - lam},
        retain_component_energy=True,
    )
    return mixed


def main():
    args = parse_args()
    structure_hash = file_sha256(STRUCTURE_FILE)
    model_hash = file_sha256(args.model_file)
    tag = f"{args.path}_win{args.window}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    data_path = args.outdir / f"{tag}.tsv"
    meta_path = args.outdir / f"{tag}.json"
    if data_path.exists() or meta_path.exists():
        raise FileExistsError(
            f"{tag}: output already exists in {args.outdir}; use a fresh output "
            "directory for a rerun"
        )
    # The grid is a decision this example makes, not a property of two-path TI,
    # and it is made per path using a heuristic about endpoint curvature.
    # lambda_grid.py holds both the reasoning and the choice,
    # so this file and integrate.py cannot disagree about where the nodes are.
    lam = lambda_at(PATH_GRIDS[args.path], args.window, args.nwin)

    atoms = read(STRUCTURE_FILE,
                 format="lammps-data", Z_of_type={1: 1, 2: 2})
    if file_sha256(STRUCTURE_FILE) != structure_hash:
        raise RuntimeError("structure file changed while it was being loaded")
    atoms.set_masses(np.full(len(atoms), 1.008))
    state = State().from_atoms(atoms)
    side = float(state.volume) ** (1.0 / 3.0)
    if 2.0 * (args.cutoff + args.skin) >= side:
        raise SystemExit(
            f"neighbour radius plus skin ({args.cutoff + args.skin:.3f} A) must "
            f"stay below half the {side:.3f} A box edge for a periodic list"
        )
    seed = window_seed(args.seed, args.path, args.window)
    cp.random.seed(seed)

    context = SimulationContext(target_temp=args.temperature)

    # --- phase 1: fluidise with the reference alone -------------------------
    # A perfect lattice is not a configuration the target potential was fitted
    # for, and turning the target on inside it produces enormous forces.  The
    # reference has a logarithmic rather than a hard-core divergence, so it
    # prepares a physically occupied fluid safely.
    if args.prepare_steps:
        warmup = reference_model(args)
        SharedNeighborList.bind({"reference": warmup}, skin=args.skin)
        ensemble = NVTNoseHoover(
            t_tau=args.t_tau, force_evaluator=ForceEvaluator.from_model(warmup))
        warmup_sim = Simulation(state, context, args.dt,
                                [MaxwellBoltzmannDistribution(args.temperature)],
                                ensemble)
        warmup_sim.run(args.prepare_steps)
        warmup_sim.finalize()
        # Keep the prepared coordinates, but start each window with a fresh
        # thermostat state matching its newly initialized momenta.
        state.remove_extension("nh_thermostat")

    # --- phase 2: the window's own Hamiltonian ------------------------------
    mixed = build_window(args, lam)
    if file_sha256(args.model_file) != model_hash:
        raise RuntimeError("target model file changed while the window was being prepared")
    ensemble = NVTNoseHoover(
        t_tau=args.t_tau, force_evaluator=ForceEvaluator.from_model(mixed))
    simulation = Simulation(state, context, args.dt,
                            [MaxwellBoltzmannDistribution(args.temperature)],
                            ensemble)
    simulation.run(args.equilibrate_steps)

    logger = WindowLogger(data_path, mixed, args.path, lam,
                          args.sample_every)
    logger.initialize()
    simulation.observers.append(logger)
    cp.cuda.Stream.null.synchronize()
    start = time.perf_counter()
    simulation.run(args.production_steps)
    cp.cuda.Stream.null.synchronize()
    seconds = time.perf_counter() - start
    simulation.finalize()
    if (file_sha256(STRUCTURE_FILE) != structure_hash or
            file_sha256(args.model_file) != model_hash):
        raise RuntimeError("structure or target model file changed during the window")

    metadata = {
        "path": args.path, "window": args.window, "nwin": args.nwin,
        "lambda": lam, "atoms": state.N,
        "volume_A3": float(state.volume),
        "structure_sha256": structure_hash,
        "target_model_sha256": model_hash,
        # Both paths here run known -> unknown (lambda = 0 is the system whose
        # free energy is already known), so both contributions add.  Recording
        # it lets integrate.py derive the sign instead of assuming one: a sign
        # that sits outside both integrals is invisible to every internal check.
        "endpoints": ("ideal gas -> reference fluid" if args.path == "reference"
                      else "reference fluid -> target"),
        "known_end": "lambda0",
        "integrand": ("U_ref" if args.path == "reference"
                      else "U_target - U_ref"),
        "mass_amu": float(atoms.get_masses()[0]),
        "base_seed": args.seed,
        "seed": seed,
        "target_temperature_K": args.temperature,
        "reference": {"p": args.p, "sigma": args.sigma,
                      "cutoff": args.cutoff,
                      "shifted": True,
                      "epsilon_eV": args.p * Constants.kB * args.temperature},
        "equilibrate_steps": args.equilibrate_steps,
        "prepare_steps": args.prepare_steps,
        "production_steps": args.production_steps,
        "sample_every": args.sample_every, "dt_ps": args.dt,
        "seconds": seconds,
    }
    with meta_path.open("x") as handle:
        handle.write(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(data_path)


if __name__ == "__main__":
    main()
