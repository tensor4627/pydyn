"""Analyze real trajectory and optimization checkpoints on a separate workstation."""

from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from pydyn import ForceEvaluator, SimulationContext, State
from pydyn.checkpoint import read_checkpoint_frame
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel
from pydyn.minimize import AtomDOF, FIRE, Minimization
from tests.checkpoint_workers.physical_state import create


def make_emt_driver(kind):
    atoms = Atoms("CuAg", positions=[[1.0, 2.0, 3.0], [3.7, 2.1, 3.0]],
                  cell=[[9.0, 0.0, 0.0], [1.2, 9.0, 0.0], [0.0, 0.0, 14.0]],
                  pbc=[True, True, False])
    state = State(r=cp.asarray(atoms.positions), atomic_number=cp.asarray(atoms.numbers),
                  m=cp.asarray(atoms.get_masses()), box=cp.asarray(atoms.cell.array),
                  pbc=cp.asarray(atoms.pbc))
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    context = SimulationContext(target_temp=300.0)
    if kind == "fire":
        return Minimization(AtomDOF(state), FIRE(), evaluator, context)
    state.p = cp.asarray([[70., -10., 0.], [-26., 5., 7.]])
    return Simulation(state, context, 0.0005, [], VelocityVerlet(evaluator))


@pytest.mark.parametrize("kind", ["nve", "history_dependent_force", "fire"])
def test_read_frame_in_analysis_process(tmp_path, kind):
    driver = create("verlet")[0] if kind == "history_dependent_force" else make_emt_driver(kind)
    if kind == "fire":
        driver.run(2, fmax=1e-8)
    else:
        driver.run(2)
    assert driver.step_count == 2
    state = driver.state
    reference = dict(positions=cp.asnumpy(state.r), atomic_numbers=cp.asnumpy(state.atomic_number),
                     masses=cp.asnumpy(state.m), cell=cp.asnumpy(state.box), pbc=cp.asnumpy(state.pbc))
    if state.p is not None:
        reference["momenta"] = cp.asnumpy(state.p)
    np.savez(tmp_path / "expected.npz", **reference)

    path = driver.save_checkpoint(tmp_path / "checkpoint.npz")
    original = path.read_bytes()
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "tests.checkpoint_workers.frame_analysis", str(tmp_path)],
        cwd=root, check=True, timeout=90,
    )
    assert path.read_bytes() == original


def test_nve_extxyz_reimport_preserves_velocities_and_temperature(tmp_path):
    sim = make_emt_driver("nve")
    sim.run(2)
    velocities = cp.asnumpy(sim.state.p / sim.state.m[:, None])
    temperature = sim.context.get_temperature(sim.state)
    assert temperature > 0

    checkpoint = sim.save_checkpoint(tmp_path / "checkpoint.npz")
    frame = read_checkpoint_frame(checkpoint)
    extxyz = tmp_path / "frame.extxyz"
    write(extxyz, frame.to_atoms())
    atoms = read(extxyz)
    imported = State().from_atoms(atoms)
    # ASE's extxyz format rounds the per-atom momentum columns to eight decimals.
    np.testing.assert_allclose(cp.asnumpy(imported.p / imported.m[:, None]), velocities,
                               rtol=0, atol=1e-8)
    assert sim.context.get_temperature(imported) == pytest.approx(temperature, rel=0, abs=1e-6)

    # Legacy scripts stored their native PyDyn momenta directly in the ASE container.
    atoms.set_momenta(cp.asnumpy(sim.state.p))
    legacy = State().from_atoms(atoms, momentum_units="pydyn")
    np.testing.assert_array_equal(cp.asnumpy(legacy.p), cp.asnumpy(sim.state.p))
