"""Opt-in real HotPP TI checks, isolated from shared Torch mocks.

Supply a trusted external eager H--He checkpoint. Tiny trajectories verify
interfaces and provenance; they do not establish free-energy convergence.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
import torch
from ase import Atoms

from pydyn import State, UFMForceModel, UFMParameter, LinearCombinationForceModel
from pydyn.forces.hotpp_force import OptimizedMiaoForceModel
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL
from pydyn.neighbors import SharedNeighborList

ROOT = Path(__file__).resolve().parents[2]
TI_INTEGRATOR = ROOT / "examples/dynamics/ti-hotpp-ufm-window/integrate.py"
MODEL = None

def ti_test_model():
    return MODEL

def check_static_oracle():
    spec = importlib.util.spec_from_file_location("ti_hotpp_fp64_oracle", ROOT / "tests/gpu_checks/hotpp_consistency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    truth = copy.deepcopy(torch.load(MODEL, map_location="cpu", weights_only=False))
    truth = truth.double().cuda().eval().requires_grad_(False)
    state = State().from_atoms(Atoms("HH", positions=[[0, 0, 0], [1.2, 0, 0]],
                                    cell=[20, 20, 20], pbc=True))
    target = OptimizedMiaoForceModel(None, model_file=str(MODEL), compile_model=False,
                                    runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL))
    reference = UFMForceModel(None, {(1, 1): UFMParameter(2.3, 1.1, 2.0, True)})
    SharedNeighborList.bind({"target": target, "reference": reference}, skin=0.5)
    mixed = LinearCombinationForceModel({"target": target, "reference": reference},
                                       retain_component_energy=True)
    expected_target, _ = module.oracle(truth, state)
    analytic = {
        POTENTIAL_ENERGY: np.asarray(0.7482538755929693),
        FORCES: np.asarray([[-1.9944379874777116, 0, 0], [1.9944379874777116, 0, 0]]),
        VIRIAL: np.diag([2.3933255849732538, 0, 0]),
    }
    for lam in (0.0, 0.35, 1.0):
        mixed.set_weights({"target": lam, "reference": 1-lam})
        mixed.compute(state, None, [POTENTIAL_ENERGY, FORCES, VIRIAL])
        for prop in (POTENTIAL_ENERGY, FORCES, VIRIAL):
            actual = cp.asnumpy(mixed.results[prop])
            expected = lam * expected_target[prop] + (1-lam) * analytic[prop]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=5e-4)
            np.testing.assert_allclose(cp.asnumpy(mixed.component_result("target", prop)),
                                       expected_target[prop], rtol=1e-4, atol=5e-4)
    print("PASS: identical-weight FP64/ASE E/F/virial", flush=True)

def run_ti_integrator(outdir, *extra):
    return subprocess.run(
        [sys.executable, str(TI_INTEGRATOR), str(outdir), *extra],
        check=False, capture_output=True, text=True, timeout=120,
    )


def check_window(tmp_path):
    """Run one coupling window and keep the raw integrand observables."""
    script = ROOT / "examples/dynamics/ti-hotpp-ufm-window/run.py"
    model = ti_test_model()
    output = tmp_path / "ti-window"
    completed = subprocess.run(
        [
            sys.executable, str(script),
            "--path", "coupling",
            "--window", "3",
            "--model-file", str(model),
            "--prepare-steps", "2",
            "--equilibrate-steps", "1",
            "--production-steps", "2",
            "--sample-every", "1",
            "--outdir", str(output),
        ],
        check=False, capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout

    table = (output / "coupling_win3.tsv").read_text(encoding="utf-8")
    header = table.splitlines()[0].split("\t")
    # Both unscaled component energies must be present: the integrand is their
    # difference, and neither can be recovered from the weighted total.
    assert "reference_energy_eV" in header
    assert "target_energy_eV" in header
    assert "dH_dlambda_eV" in header
    assert len(table.splitlines()) >= 2

    metadata = json.loads((output / "coupling_win3.json").read_text())
    assert metadata["path"] == "coupling"
    assert metadata["atoms"] > 0
    assert 0.0 < metadata["lambda"] <= 1.0


def check_both_paths(tmp_path):
    """run.py's own output, consumed by the real integrate.py.

    Every other TI test here covers one side: run.py is smoke-tested alone, and
    the integrator is tested against windows this file writes itself.  So the
    interface between them is assumed rather than exercised, and the two files
    agree only by both reading lambda_grid.PATH_GRIDS.  That is the agreement a
    demonstration cannot afford to break -- an example that does not run is not
    an example, however sound the library underneath it is.

    nwin = 2 is the smallest grid on which the two legs differ ([0, 1/4, 1] for
    the reference against [0, 1/2, 1] for the coupling), so it is also the
    smallest one that would catch a per-path mismatch rather than a shared bug.
    """
    script = ROOT / "examples/dynamics/ti-hotpp-ufm-window/run.py"
    model = ti_test_model()
    outdir = tmp_path / "ti-end-to-end"
    for path_name in ("reference", "coupling"):
        for index in range(3):
            completed = subprocess.run(
                [sys.executable, str(script),
                 "--path", path_name, "--window", str(index), "--nwin", "2",
                 "--model-file", str(model),
                 "--prepare-steps", "2", "--equilibrate-steps", "1",
                 "--production-steps", "2", "--sample-every", "1",
                 "--outdir", str(outdir)],
                check=False, capture_output=True, text=True, timeout=180,
            )
            assert completed.returncode == 0, (
                f"{path_name} window {index} failed:\n"
                + (completed.stderr or completed.stdout))

    completed = run_ti_integrator(outdir, "--nwin", "2")
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "F_target" in completed.stdout


def main():
    global MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    MODEL = args.model.resolve(strict=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    import pydyn
    assert Path(pydyn.__file__).resolve().parent.parent == ROOT
    check_static_oracle()
    check_window(args.outdir)
    check_both_paths(args.outdir)
    print("PASS: coupling window and both TI paths", flush=True)

if __name__ == "__main__":
    main()
