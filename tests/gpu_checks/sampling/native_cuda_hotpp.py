"""Native HotPP plus real pyGAS, using only a synthetic periodic N/Ga pair.

Run this optional file explicitly with --confcutdir=tests/gpu_checks/sampling.
The ordinary sampling suite must not load HotPP or compile its native library.
These short trajectories check execution and exact history order only.
"""
import hashlib

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel, OptimizedMiaoForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
from pydyn.state import State
from pygas.pydyn import PyGASForceModel, load_checkpoint, save_checkpoint
from pygas.runtime import SamplingConfig
from tests.gpu_checks.hotpp_resident import PROPERTIES, fp64, native_weights
from .models import PairMetaD, PairOPES


def _build(weights, mode, directory):
    atoms = Atoms(numbers=[7, 31], positions=[[.3, .2, .5], [11.1, .5, .4]],
                  cell=[[12., .1, 0.], [0., 12., .2], [0., 0., 12.]], pbc=True)
    state = State().from_atoms(atoms)
    state.p = cp.asarray([[.3, .2, .1], [-.3, -.2, -.1]], dtype=cp.float64)
    physical = OptimizedMiaoForceModel(
        SmallCellNeighborList(5.), model_file=weights, backend="native_cuda",
        radial_table="inline", compensated=False, runtime_properties=PROPERTIES)
    config = SamplingConfig(mode, (7, 31), 1, 3., 8, history_capacity=32,
                            deposit_interval=2 if mode == "metad" else None, kernel_capacity=8)
    bias = PyGASForceModel(PairMetaD() if mode == "metad" else PairOPES(),
                            config, SmallCellNeighborList(3.), log_dir=directory)
    models = {"physical": physical, "bias": bias}
    SharedNeighborList.bind(models, skin=.3)
    evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(models))
    sim = Simulation(state, SimulationContext(), .0001, [], VelocityVerlet(evaluator), hooks=[bias])
    return sim, evaluator, physical, bias.runtime


def _steps(path):
    return [int(row.split()[0]) for row in path.read_text().splitlines() if not row.startswith("#")]


def _observe(sim, runtime, mode, logs, first):
    seen = []
    log = logs / ("GASCVsteps.txt" if mode == "metad" else "OPES_COLVAR")

    def observer(driver):
        step = driver.step_count
        assert runtime.last_step == step and runtime.revision == step + 1
        assert _steps(log) == list(range(first, step+1))  # Log before callback.
        cv = runtime.current["cv_now"].item()
        distances = neighbor_list("d", driver.state.to_atoms(), 3., self_interaction=False)
        assert len(distances) == 2 and cv == pytest.approx(distances.mean(), abs=1e-12, rel=0.)
        if mode == "metad":
            assert runtime.state["saved_cv_nums"].item() == step//2
            centers = runtime.state["cv_traj"][:step//2, 0]
            if step % 2 == 0:
                assert centers[-1].item() == cv
            # Even on a deposition step the applied bias excludes the new hill.
            old = centers[:(step-1)//2]
            expected = .001 * torch.exp(-.5*((old-cv)/.15)**2).sum().item()
            assert runtime.current["bias"].item() == pytest.approx(expected, abs=1e-12, rel=0.)
        else:
            assert runtime.current["opes_deposited"].item() == int(step % 2 == 0)
            if step >= 2 and (step >= first + 1 or step % 2 == 0):
                assert _steps(logs/"OPES_KERNELS") == [k for k in range(first, step+1) if k and k % 2 == 0]
        seen.append(step)

    sim.attach(observer, interval=1)
    report = sim.prepare(backend="device")
    # Dynamic histories require the checked sampling boundary.
    assert report["execution_type"] != "resident" and report["python_boundaries"], report
    return seen


def _packet(weights, sim, evaluator, physical, runtime):
    # Re-read the complete committed packet after invalidation. The bias must
    # not see the newly deposited hill until the next geometry update.
    before = runtime.state_dict()
    calls = runtime.model_calls
    # Evaluator invalidation clears its mapping. Keep references to the
    # original arrays to check ownership across subsequent evaluations.
    total = dict(evaluator.compute(sim.state, sim.conditions, PROPERTIES))
    stored = {k: v.copy() for k, v in total.items()}
    ref, _ = fp64(weights, sim.state)
    combined = evaluator.registry.default_model
    for prop, key, limit in ((POTENTIAL_ENERGY, "energy", 2e-4),
                             (FORCES, "forces", 1e-3), (VIRIAL, "virial", 2e-3)):
        raw = combined.component_result("physical", prop)
        bias = combined.component_result("bias", prop)
        assert len({a.data.ptr for a in (raw, bias, total[prop], physical.results[prop],
                                         combined.components["bias"].results[prop])}) == 5
        np.testing.assert_allclose(cp.asnumpy(raw), ref[key].reshape(raw.shape), rtol=0, atol=limit)
        cp.testing.assert_allclose(total[prop], raw+bias, rtol=0, atol=1e-13)
    sim.invalidate_caches()
    again = evaluator.compute(sim.state, sim.conditions, PROPERTIES)
    assert runtime.model_calls == calls and runtime.revision == before["revision"]
    for field in ("state", "current"):
        for name, value in before[field].items():
            torch.testing.assert_close(getattr(runtime, field)[name].cpu(), value, rtol=0, atol=0)
    for prop, value in stored.items():
        cp.testing.assert_allclose(again[prop], value, rtol=0, atol=1e-7)
    return total[FORCES], stored[FORCES]


@pytest.mark.parametrize("mode", ["metad", "opes"])
def test_native_cuda_hotpp_sampling_restart(mode, native_weights, tmp_path):
    continuous, ev, physical, run = _build(native_weights, mode, tmp_path/"full")
    fresh, ev2, physical2, resumed = _build(native_weights, mode, tmp_path/"resumed")
    identity = physical.physical_id + ":" + hashlib.sha256(native_weights.read_bytes()).hexdigest()
    try:
        seen = _observe(continuous, run, mode, tmp_path/"full", 0)
        continuous.run(2)
        retained, snapshot = _packet(native_weights, continuous, ev, physical, run)
        path = save_checkpoint(continuous, tmp_path/"sampling.pt", physical_id=identity)
        load_checkpoint(fresh, path, physical_id=identity)
        seen2 = _observe(fresh, resumed, mode, tmp_path/"resumed", 3)
        assert resumed.last_step == 2 and resumed.model_calls == 0
        assert run.current["forces"].data_ptr() != resumed.current["forces"].data_ptr()
        for step in range(3, 7):
            continuous.run(1)
            fresh.run(1)
            assert run.last_step == resumed.last_step == step
            for key in ("r", "p", "box"):
                cp.testing.assert_allclose(getattr(continuous.state, key), getattr(fresh.state, key),
                                           rtol=0, atol=1e-10)
            for field in ("state", "current"):
                for key, value in getattr(run, field).items():
                    other = getattr(resumed, field)[key]
                    torch.testing.assert_close(value, other, rtol=1e-10, atol=1e-11)
        assert seen == [1, 2, 3, 4, 5, 6] and seen2 == [3, 4, 5, 6]
        assert run.model_calls == 7 and resumed.model_calls == 4
        assert physical.runtime.captures == physical2.runtime.captures == 1
        cp.testing.assert_array_equal(retained, snapshot)
        _packet(native_weights, fresh, ev2, physical2, resumed)
    finally:
        continuous.finalize()
        fresh.finalize()
