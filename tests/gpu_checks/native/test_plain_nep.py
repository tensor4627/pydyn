"""Real-GPU ordinary NEP trajectories; model and native library are supplied externally."""
import gc
import os

import cupy as cp
import numpy as np
import pytest
from ase.build import bulk

from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import VelocityVerlet, NVTNoseHoover
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.neighbors import SharedNeighborList


@pytest.fixture
def make_plain():
    model = os.getenv("PYDYN_PAIRS_MODEL")
    library = os.getenv("PYDYN_PAIRS_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY")
    pytest.importorskip("pydyn.dynamics._native_device")
    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3)

    def make(kind):
        state = State().from_atoms(atoms)
        state.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (len(atoms), 3)))
        physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        SharedNeighborList.bind({"nep": physical}, skin=.3)
        evaluator = ForceEvaluator.from_model(physical)
        ensemble = VelocityVerlet(evaluator) if kind == "nve" else NVTNoseHoover(.1, evaluator)
        sim = Simulation(state, SimulationContext(target_temp=300., constraints=[]), .001, [], ensemble)
        return sim, physical

    yield make
    gc.collect()
    cp.cuda.runtime.deviceSynchronize()
    cp.get_default_memory_pool().free_all_blocks()


@pytest.mark.parametrize("kind", ["nve", "nhc"])
def test_plain_native_matches_unprepared_steps(make_plain, kind):
    (reference, _), (native, physical) = make_plain(kind), make_plain(kind)
    reference.initialize()
    native.initialize()
    before = native.state.copy()
    from pydyn.dynamics.compiler.npt import lower_program
    from pydyn.dynamics._resident_execution import native_support
    instructions, lowering_reason = lower_program(native)
    assert instructions is not None, lowering_reason
    assert native_support(native, instructions) is None
    report = native.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    for name in ("r", "p", "box"):
        cp.testing.assert_array_equal(getattr(before, name), getattr(native.state, name))
    native.step = lambda: (_ for _ in ()).throw(AssertionError("Entered Python step"))
    reference.run(3)
    native.run(1)
    native.run(2)
    for name in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(reference.state, name), getattr(native.state, name), rtol=0, atol=1e-10)
    assert physical.evaluation_count > 0


def test_midstep_native_failure_locks_without_advancing_counters(make_plain):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store
    from pydyn.dynamics.compiler.ir import literal
    sim, _ = make_plain('nve')
    overflow = PointwiseOp(PointwiseProgram((Store('r', literal(1e308) * literal(1e308)),)))
    sim.ensemble.op_list.insert(-1, (overflow, 1.))
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    with pytest.raises(ValueError, match='Geometry must be finite'):
        sim.run(1)
    assert sim._failed and sim.step_count == 0 and sim.time == 0.
    with pytest.raises(RuntimeError, match='fresh checkpoint'):
        sim.prepare(backend='device')


def test_class_evaluator_override_preserves_checked_force_composition(make_plain, monkeypatch):
    reference, _ = make_plain('nve')
    compiled, _ = make_plain('nve')
    original = ForceEvaluator.compute
    calls = []
    def doubled(self, *args, **kwargs):
        values = dict(original(self, *args, **kwargs))
        if 'forces' in values:
            values['forces'] = values['forces'] * 2.
            calls.append(1)
        return values
    monkeypatch.setattr(ForceEvaluator, 'compute', doubled)
    report = compiled.prepare(backend='device')
    assert report['execution_type'] != 'resident', report
    reference.run(3)
    compiled.run(3)
    assert calls
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(reference.state, name), getattr(compiled.state, name),
                                   rtol=0, atol=1e-10)


@pytest.mark.parametrize('compatibility', [False, True])
def test_operator_owned_nep_enters_resident(make_plain, compatibility):
    from pydyn.dynamics.ensembles.base import Ensemble
    reference, _ = make_plain('nve')
    sim, _ = make_plain('nve')
    evaluator = sim.ensemble.op_list[0][0].force_evaluator
    ensemble = Ensemble()
    ensemble.op_list = sim.ensemble.op_list
    sim.ensemble = ensemble
    if compatibility:
        # A valid but unused ensemble route must not replace the actual route.
        ensemble.force_evaluator = reference.ensemble.force_evaluator
    sim.initialize()
    before = sim.state.copy()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    assert sim._execution_plan.resident_execution.binding.base is evaluator
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(before, name))
    sim.step = lambda: (_ for _ in ()).throw(AssertionError('Entered Python step'))
    reference.run(2)
    sim.run(2)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(sim.state, name), getattr(reference.state, name),
                                   rtol=0, atol=1e-10)
