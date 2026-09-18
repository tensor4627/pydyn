"""Reproducible native GPUMD parity, finite-difference and moving-MD timing."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace

import cupy as cp
import numpy as np
from ase.build import bulk
from ase.io import read, write

from pydyn.state import State
from pydyn.forces import NEPForceModel, ForceEvaluator
from pydyn.dynamics import OptimizedVelocityVerlet
from pydyn.constants import Constants
from pydyn.dynamics import Simulation
from pydyn.context import SimulationContext


def state_of(atoms):
    return State().from_atoms(atoms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gpumd", type=Path, required=True)
    p.add_argument("--library", type=Path, default=Path("build/nep/libpydyn_nep.so"))
    p.add_argument("--output", type=Path, default=Path("benchmarks/nep_native_20260918"))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    args.model, args.gpumd = args.model.resolve(), args.gpumd.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(917)
    report = {"parity": [], "timings": [], "gpu_samples": []}
    for _ in range(2):
        report["gpu_samples"].append(subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv"], text=True))
        time.sleep(2)
    model = NEPForceModel(args.model, library=args.library, fixed_cell=True)
    for name, rep, skew, pbc in [("small", 2, False, True), ("large", 5, False, True),
                                  ("skew", 3, True, True), ("mixed", 3, True, [True,True,False])]:
        atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(rep)
        if skew:
            cell = atoms.cell.array.copy()
            cell[1,0] = 0.17*cell[0,0]
            atoms.set_cell(cell, scale_atoms=True)
        atoms.pbc = pbc
        atoms.positions += rng.normal(0, 0.025, atoms.positions.shape)
        atoms.wrap()
        run = args.output / name
        run.mkdir(exist_ok=True)
        write(run / "model.xyz", atoms)
        (run / "run.in").write_text(f"potential {args.model}\nvelocity 1\nensemble nve\ntime_step 0.000001\ndump_exyz 1 1 1 1\nrun 1\n")
        (run / "dump.xyz").unlink(missing_ok=True)
        native = subprocess.run([str(args.gpumd)], cwd=run, text=True, capture_output=True)
        (run / "stdout.log").write_text(native.stdout + native.stderr)
        native.check_returncode()
        reference = read(run / "dump.xyz", index=-1)
        state = state_of(reference)
        model.compute(state)
        energy = float(model.results["potential_energy"])
        forces = cp.asnumpy(model.results["forces"])
        virial = cp.asnumpy(model.results["virial"])
        ref_energy = reference.get_potential_energy()
        ref_virial = np.asarray(reference.info["virial"]).reshape(3,3)
        row = {"case": name, "atoms": len(atoms), "energy_abs_eV": abs(energy-ref_energy),
               "force_max_eV_A": float(np.max(abs(forces-reference.get_forces()))),
               "virial_max_eV": float(np.max(abs(virial-ref_virial)))}
        assert row["energy_abs_eV"]/len(atoms) < 2e-5, row
        assert row["force_max_eV_A"] < 3e-4, row
        assert row["virial_max_eV"]/len(atoms) < 3e-5, row
        # Energy derivative independently checks sign and full tensor convention.
        if name == "skew":
            eps = 0.002
            errors = []
            for a,b in [(i,j) for i in range(3) for j in range(3)]:
                values = []
                for sign in (-1,1):
                    strained = reference.copy()
                    transform = np.eye(3); transform[a,b] += sign*eps
                    strained.set_cell(reference.cell.array @ transform, scale_atoms=True)
                    model.compute(state_of(strained), properties=["potential_energy"])
                    values.append(float(model.results["potential_energy"]))
                errors.append(abs(-(values[1]-values[0])/(2*eps)-virial[a,b])/len(atoms))
            row["strain_derivative_max_eV_atom"] = max(errors)
            assert max(errors) < 0.02, row
        # Unwrapped coordinates must give the same force and energy.
        shifted = reference.copy()
        shift = np.array([3,-2,1])*np.asarray(reference.pbc)
        shifted.positions += shift @ reference.cell.array
        model.compute(state_of(shifted))
        row["unwrapped_force_max"] = float(np.max(abs(cp.asnumpy(model.results["forces"])-forces)))
        assert row["unwrapped_force_max"] < 3e-4, row
        report["parity"].append(row)
        print(row, flush=True)
    # Step-by-step integration parity using one common initialized state.
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(3)
    atoms.positions += rng.normal(0, 0.01, atoms.positions.shape)
    velocities = rng.normal(size=atoms.positions.shape) * np.sqrt(
        Constants.kB*300/(atoms.get_masses()[:,None]*Constants.mv2_to_e))
    atoms.set_velocities(velocities)
    run = args.output / "trajectory"
    run.mkdir(exist_ok=True)
    native_atoms = atoms.copy(); native_atoms.arrays["vel"] = velocities/1000
    write(run/"model.xyz", native_atoms, columns=["symbols","positions","vel"])
    (run/"run.in").write_text(f"potential {args.model}\nensemble nve\ntime_step 1\ndump_exyz 1 1 1\nrun 100\n")
    (run/"dump.xyz").unlink(missing_ok=True)
    native = subprocess.run([str(args.gpumd)], cwd=run, capture_output=True, text=True)
    (run/"stdout.log").write_text(native.stdout+native.stderr); native.check_returncode()
    state = state_of(atoms)
    model = NEPForceModel(args.model, library=args.library, fixed_cell=True)
    ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
    context = SimpleNamespace(constraints=[])
    errors = []
    for reference in read(run/"dump.xyz", index=":"):
        ensemble.step(state, context, 0.001)
        delta = cp.asnumpy(state.r)-reference.positions
        frac = delta @ np.linalg.inv(atoms.cell.array)
        delta -= np.rint(frac) @ atoms.cell.array
        errors.append(float(np.max(abs(delta))))
    report["trajectory_max_position_A"] = max(errors)
    assert max(errors) < 1e-4, report["trajectory_max_position_A"]
    for rep in (5, 10, 20):
        atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(rep)
        atoms.positions += rng.normal(0, 0.01, atoms.positions.shape)
        # State.from_atoms currently copies momenta numerically; construct them
        # explicitly in PyDyn's amu*Angstrom/ps convention.
        velocities = rng.normal(size=atoms.positions.shape) * np.sqrt(
            Constants.kB * 300 / (atoms.get_masses()[:,None] * Constants.mv2_to_e))
        velocities -= (velocities*atoms.get_masses()[:,None]).sum(axis=0)/atoms.get_masses().sum()
        atoms.set_velocities(velocities)
        for repeat in range(args.repeats):
            state = state_of(atoms)
            model = NEPForceModel(args.model, library=args.library, fixed_cell=True)
            ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
            simulation = Simulation(state, SimulationContext(constraints=[]), 0.001, [], ensemble)
            simulation.run(50)
            cp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            simulation.run(args.steps)
            cp.cuda.Stream.null.synchronize()
            elapsed = time.perf_counter()-start
            # Same initial coordinates/velocities, in GPUMD Angstrom/fs units.
            native_atoms = atoms.copy()
            native_atoms.arrays["vel"] = velocities / 1000
            run = args.output / f"timing_n{len(atoms)}_r{repeat}"
            run.mkdir(exist_ok=True)
            write(run / "model.xyz", native_atoms, columns=["symbols", "positions", "vel"])
            (run / "run.in").write_text(f"potential {args.model}\nensemble nve\ntime_step 1\nrun 50\nrun {args.steps}\n")
            native = subprocess.run([str(args.gpumd)], cwd=run, text=True, capture_output=True)
            (run / "stdout.log").write_text(native.stdout+native.stderr)
            native.check_returncode()
            times = re.findall(r"Time used for this run = ([\deE+.-]+) second", native.stdout)
            native_time = float(times[-1])
            row = {"atoms": len(atoms), "repeat": repeat, "steps": args.steps,
                   "pydyn_ms_step": elapsed/args.steps*1000,
                   "gpumd_ms_step": native_time/args.steps*1000,
                   "pydyn_over_gpumd": elapsed/native_time}
            report["timings"].append(row)
            print(row, flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    (args.output / "report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
