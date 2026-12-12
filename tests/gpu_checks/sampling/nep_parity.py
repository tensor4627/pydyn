"""NEP + static bias parity against actual GPU-Sampling, including new AOTI export.

Engineering fixture: 64-atom perturbed cubic GaN, mean directed neighbor distance
umbrella, 300 K initial velocities, eight 0.1 fs NVE steps. Not a convergence test.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
import torch
from ase.build import bulk
from ase.io import read, write

from examples.nep_sampling import MeanDistanceUmbrella
from pydyn.state import State
from pydyn.constants import Constants
from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces.nep_force import NEPForceModel
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pygas.pydyn import PyGASForceModel, save_checkpoint, load_checkpoint
from pygas.resources import SKILLS_ROOT
from pygas.runtime import SamplingConfig
from pygas.base.artifact import export_model_bundle, representative_inputs_from_atoms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "library", "gpumd", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    for key in ("model", "library", "gpumd"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    root = args.output.resolve() / datetime.now(timezone.utc).strftime("nep-parity-%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True)
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(2)
    rng = np.random.default_rng(314)
    atoms.positions += rng.normal(0, 0.01, atoms.positions.shape)
    velocities = rng.normal(size=atoms.positions.shape) * np.sqrt(
        Constants.kB * 300 / (atoms.get_masses()[:, None] * Constants.mv2_to_e))
    cfg = SamplingConfig("static", tuple(map(int, atoms.numbers)), 1, 3.0, 64)
    model = MeanDistanceUmbrella(2.0, 0.2).double().cuda().eval()
    inputs = representative_inputs_from_atoms(model, atoms, route="bias", neighbor_rc=3.0,
                                             history_capacity=2, device="cuda")
    write(root / "structure.xyz", atoms)
    bundle = export_model_bundle(model, inputs, root / "umbrella", route="bias",
        formats=("torchscript", "aoti"), deployment_backend="aoti", neighbor_rc=3.0,
        max_neighbors=64, build_source=Path(__file__), structure=root / "structure.xyz",
        scientific_metadata={"atomic_numbers": list(map(int, atoms.numbers)), "sampling_mode": "static",
                             "cv": "mean_directed_MIC_distance_A", "center_A": 2.0,
                             "stiffness_eV_A2": 0.2, "engineering_fixture": True})
    physical_id = "NEP:" + hashlib.sha256(args.model.read_bytes()).hexdigest()

    def make(artifact, geometry=atoms):
        state = State().from_atoms(geometry)
        state.p = cp.asarray(velocities * geometry.get_masses()[:, None])
        physical = NEPForceModel(args.model, library=args.library)
        bias = PyGASForceModel(artifact, cfg, CudaNeighborList(len(atoms), 64, 3.0))
        evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(
            {"physical": physical, "bias": bias}))
        sim = Simulation(state, SimulationContext(constraints=[]), 0.0001, [],
                         VelocityVerlet(evaluator), hooks=[bias])
        return sim, bias

    results = {"scope": __doc__, "torch": torch.__version__, "cases": [],
               "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (args.model, args.library, args.gpumd)}}
    write_gascfg = SKILLS_ROOT / "pygas-check-gpumd-contract/scripts/write_gascfg.py"
    for artifact in (bundle.torchscript, bundle.aoti):
        run = root / artifact.suffix[1:]
        run.mkdir()
        initial = atoms.copy()
        initial.arrays["vel"] = velocities / 1000.0
        initial.arrays["mass"] = initial.get_masses()
        write(run / "model.xyz", initial, columns=["symbols", "positions", "mass", "vel"])
        command = [sys.executable, str(write_gascfg),
                   str(run / "model.xyz"), str(run / "GAScfg.yaml"), "--mode", "bias", "--model", str(artifact),
                   "--cv-size", "1", "--neighbor-rc", "3", "--max-neighbors", "64", "--max-cv-nums", "2",
                   "--cv-storage-interval", "100", "--cv-log-interval", "1"]
        handoff = json.loads(subprocess.check_output(command, text=True))
        (run / "run.in").write_text(f"potential {args.model}\n{handoff['run_in']}\nensemble nve\ntime_step 0.1\ndump_exyz 1 1 1 1\nrun 8\n")
        proc = subprocess.run([str(args.gpumd)], cwd=run, capture_output=True, text=True)
        (run / "stdout.log").write_text(proc.stdout + proc.stderr)
        proc.check_returncode()
        frames = read(run / "dump.xyz", index=":")
        assert len(frames) == 8
        sim, bias = make(artifact)
        sim.initialize()
        expected_log = [[float(bias.runtime.current["bias"]),
                         float(bias.runtime.current["cv_now"][0]),
                         float(bias.runtime.current["forces"].norm(dim=1).mean())]]
        positions = []
        packet_errors = []
        for frame in frames:
            sim.step()
            delta = cp.asnumpy(sim.state.r) - frame.positions
            delta -= np.rint(delta @ np.linalg.inv(atoms.cell.array)) @ atoms.cell.array
            positions.append(float(np.max(np.abs(delta))))
            probe, probe_bias = make(artifact, frame)
            probe.initialize()
            expected_log.append([float(probe_bias.runtime.current["bias"]),
                                 float(probe_bias.runtime.current["cv_now"][0]),
                                 float(probe_bias.runtime.current["forces"].norm(dim=1).mean())])
            packet = probe.ensemble.force_evaluator.compute(probe.state, probe.conditions)
            packet_errors.append([abs(float(packet["potential_energy"]) - frame.get_potential_energy()),
                float(np.max(np.abs(cp.asnumpy(packet["forces"]) - frame.get_forces()))),
                float(np.max(np.abs(cp.asnumpy(packet["virial"]) - np.asarray(frame.info["virial"]).reshape(3, 3))))])
        # GPU-Sampling's legacy log writes six significant digits. Match
        # explicit step-0 + eight final-geometry rows at that output precision.
        logged = np.loadtxt(run / "GASCVlog.txt", ndmin=2)
        assert logged.shape == (9, 3), logged.shape
        log_errors = np.max(np.abs(logged - np.asarray(expected_log)), axis=0)
        assert log_errors[0] < 5.1e-10 and log_errors[1] < 5.1e-6 and log_errors[2] < 5.1e-12, log_errors
        errors = np.max(packet_errors, axis=0)
        assert max(positions) < 1e-4, positions
        assert errors[0] / len(atoms) < 2e-5 and errors[1] < 3e-4 and errors[2] / len(atoms) < 3e-5, errors
        checkpoint = save_checkpoint(sim, run / "checkpoint.pt", physical_id=physical_id)
        sim.run(4)
        resumed, restored_bias = make(artifact)
        load_checkpoint(resumed, checkpoint, physical_id=physical_id)
        resumed.run(4)
        cp.testing.assert_array_equal(sim.state.r, resumed.state.r)
        cp.testing.assert_array_equal(sim.state.p, resumed.state.p)
        row = {"artifact": str(artifact), "position_max_A": max(positions),
               "energy_max_eV": float(errors[0]), "force_max_eV_A": float(errors[1]),
               "virial_max_eV": float(errors[2]), "restart": "exact",
               "cv_log_max_A": float(log_errors[1]), "bias_log_max_eV": float(log_errors[0]),
               "mean_bias_force_log_max_eV_A": float(log_errors[2]),
               "log_columns": ["bias_eV", "cv_A", "mean_bias_force_eV_A"],
               "log_significant_digits": 6, "log_steps": list(range(9))}
        results["cases"].append(row)
        print(json.dumps(row), flush=True)
    results["status"] = "passed"
    (root / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    print(root / "report.json", flush=True)


if __name__ == "__main__":
    main()
