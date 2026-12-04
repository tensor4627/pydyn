"""Optional real NEP + MetaD NPT cache regression, small GaN fixture."""
import os

import cupy as cp
import numpy as np
import pytest
import torch
from ase.build import bulk

from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import Simulation, MTTKNPT
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces import ForceEvaluator, NEPForceModel, LinearCombinationForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.neighbors import SharedNeighborList
from pygas.pydyn import PyGASForceModel, load_checkpoint, save_checkpoint
from pygas.runtime import SamplingConfig
from .models import PairMetaD


class UncachedNEP(NEPForceModel):
    """Same native kernel, deliberately recomputed for every property read."""
    def cache_matches(self, state, context):
        return False


@pytest.mark.parametrize('repeat', [2, 3])
def test_nep_metad_npt_cache_and_restart(tmp_path, repeat):
    model, library = os.getenv("PYDYN_NEP_MODEL"), os.getenv("PYDYN_NEP_LIBRARY")
    if not model or not library:
        pytest.skip("set PYDYN_NEP_MODEL (Ga/N) and PYDYN_NEP_LIBRARY")
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat)
    n = len(atoms)
    atoms.positions += np.random.default_rng(431).normal(0, 0.01, (n, 3))
    config = SamplingConfig("metad", tuple(map(int, atoms.numbers)), 1, 3.0, 64,
                            history_capacity=16, deposit_interval=2)

    def make(cls=NEPForceModel):
        state = State().from_atoms(atoms)
        state.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (n, 3)))
        physical = cls(model, library=library, neighbor_backend="gpumd" if cls is UncachedNEP else "auto")
        bias_neighbors = CudaNeighborList(n, 64, 3.0)
        bias = PyGASForceModel(PairMetaD(), config, bias_neighbors)
        if physical.neighbor_backend == "pydyn":
            SharedNeighborList.bind({"nep":physical, "sampling":bias})
        combination = LinearCombinationForceModel({"physical": physical, "bias": bias})
        if cls is UncachedNEP:
            # The uncached reference must reach the child on every request.
            combination.cache_state_fields = None
        evaluator = ForceEvaluator.from_model(combination)
        context = SimulationContext(target_temp=300., constraints=[],
            target_stress=TargetStress.constant({"x": 0., "y": 0., "z": 0.}))
        sim = Simulation(state, context, 0.0001, [],
            MTTKNPT(0.1, BarostatConfig.iso(1.0), evaluator), hooks=[bias])
        return sim, bias, physical

    sim, bias, physical = make()
    reference, _, uncached = make(UncachedNEP)
    sim.run(4)
    reference.run(4)
    assert physical.evaluation_count == 5  # initial geometry + one per MD step
    assert uncached.evaluation_count >= 16
    assert physical.type_mapping_count == 1
    if physical.neighbor_backend == "pydyn":
        assert physical.configuration_count == 1  # only static types reach NEP
        assert physical.neighbor_list.service.geometry_count == 5
        assert physical.neighbor_list.service._master.cell_policy == 'lammps'
        assert physical.neighbor_list.service._master._reference_single_image == (repeat == 3)
    else:
        assert physical.configuration_count == 5
    assert float(cp.max(cp.abs(sim.state.box-cp.asarray(atoms.cell.array)))) > 1e-10
    # External-image and native-MIC paths round FP32 distances differently.
    # Compare momenta as velocities (A/ps), rather than a mass-dependent bound.
    cp.testing.assert_allclose(sim.state.r, reference.state.r, rtol=0, atol=1e-7)
    cp.testing.assert_allclose(sim.state.box, reference.state.box, rtol=0, atol=1e-8)
    cp.testing.assert_allclose(sim.state.p/sim.state.m[:,None],
                               reference.state.p/reference.state.m[:,None], rtol=0, atol=5e-6)
    assert bias.runtime.state["saved_cv_nums"].item() == 2
    calls = physical.evaluation_count
    owned_force = physical.results["forces"].copy()
    for prop in ("forces", "virial", "potential_energy"):
        packet = sim.ensemble.force_evaluator.compute(sim.state, sim.conditions, [prop])
        cp.testing.assert_array_equal(packet[prop], physical.results[prop] + bias.results[prop])
    assert physical.evaluation_count == calls
    cp.testing.assert_array_equal(physical.results["forces"], owned_force)
    path = save_checkpoint(sim, tmp_path / "nep.pt", physical_id="GaN-cache-test")
    sim.run(2)
    resumed, next_bias, _ = make()
    load_checkpoint(resumed, path, physical_id="GaN-cache-test")
    resumed.run(2)
    for field in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(sim.state, field), getattr(resumed.state, field),
                                   rtol=0, atol=1e-10)
    for name in bias.runtime.state:
        torch.testing.assert_close(bias.runtime.state[name], next_bias.runtime.state[name],
                                   rtol=0, atol=1e-10)
