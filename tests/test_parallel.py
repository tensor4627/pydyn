"""Real-CuPy regression for disconnected NEP batching and ordinary operators."""
import os

import cupy as cp
import numpy as np
import pytest
from ase.build import bulk

from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation, ParallelSimulation, VelocityVerlet, NVTNoseHoover, NVTBerendsen
from pydyn.forces import NEPBatch, NEPForceModel, ForceEvaluator


@pytest.fixture
def artifacts():
    model, library = os.getenv("PYDYN_NEP_MODEL"), os.getenv("PYDYN_NEP_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_NEP_MODEL and PYDYN_NEP_LIBRARY to real GaN artifacts")
    return model, library


def make_states():
    states = []
    for index, repeat in enumerate((2, 3)):
        atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat)
        atoms.positions += np.random.default_rng(71 + index).normal(0, .008, atoms.positions.shape)
        state = State().from_atoms(atoms)
        state.p = cp.asarray(np.random.default_rng(41 + index).normal(0, 2., state.r.shape))
        states.append(state)
    return states


def make_sims(states, models, kind="nve"):
    sims = []
    for index, (state, model) in enumerate(zip(states, models)):
        evaluator = ForceEvaluator.from_model(model)
        ensemble = {"nve": lambda: VelocityVerlet(evaluator),
                    "nhc": lambda: NVTNoseHoover(.1, evaluator),
                    "berendsen": lambda: NVTBerendsen(.1, evaluator)}[kind]()
        sims.append(Simulation(state, SimulationContext(target_temp=280. + 20 * index,
                                                       constraints=[]), .001, [], ensemble))
    return sims


@pytest.mark.parametrize('candidate_api', [False, True])
def test_batch_matches_independent_native_and_owns_packets(artifacts, candidate_api):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib)
    if not candidate_api:
        batch._batch_candidates = None  # older-library fallback, never a production switch
    batch.compute()
    assert batch.backend == ('candidates' if candidate_api and batch._batch_candidates else 'filtered')
    assert batch._model._engine is not None
    assert batch.evaluation_count == batch._model.evaluation_count == 1
    assert batch._model._key[0] == sum(s.N for s in states)
    for state, model in zip(states, batch.models):
        reference = NEPForceModel(path, library=lib, neighbor_backend="gpumd")
        reference.compute(state)
        for prop in model.implemented_properties:
            cp.testing.assert_allclose(model.results[prop], reference.results[prop], rtol=0, atol=3e-4)
    old = batch.models[1].results['forces']
    saved = old.copy()
    states[0].r[0, 0] += .01
    batch.models[0].compute(states[0])
    assert batch.evaluation_count == 2
    cp.testing.assert_array_equal(old, saved)
    cp.testing.assert_array_equal(batch.models[1].results['forces'], saved)
    states[0].p += .1
    batch.compute()
    assert batch.evaluation_count == 2
    batch.models[0].invalidate_results()
    batch.compute()
    assert batch.evaluation_count == 3


@pytest.mark.parametrize("kind", ["nve", "nhc", "berendsen"])
def test_parallel_matches_independent_trajectories_and_callbacks(artifacts, kind):
    path, lib = artifacts
    states, refs = make_states(), make_states()
    batch = NEPBatch(path, states, library=lib)
    sims = make_sims(states, batch.models, kind)
    references = make_sims(refs, [NEPForceModel(path, library=lib, neighbor_backend="pydyn")
                                for _ in refs], kind)
    events = []
    for index, sim in enumerate(sims):
        sim.attach(lambda s, i=index: events.append((i, s.step_count)), interval=2)
    parallel = ParallelSimulation(sims, batch)
    parallel.run(2)
    parallel.run(2)
    for reference in references:
        reference.run(4)
    for sim, ref in zip(sims, references):
        assert sim.step_count == ref.step_count == 4
        for name in ('r', 'p', 'box'):
            cp.testing.assert_allclose(getattr(sim.state, name), getattr(ref.state, name), rtol=0, atol=1e-9)
        for (_, actual), (_, expected) in zip(sim.state.iter_extensions(), ref.state.iter_extensions()):
            for name, value in vars(actual).items():
                if isinstance(value, cp.ndarray):
                    cp.testing.assert_allclose(value, getattr(expected, name), rtol=0, atol=1e-9)
    assert events == [(0, 2), (1, 2), (0, 4), (1, 4)]
    assert batch.evaluation_count == 5


def test_fixed_cell_and_alias_checks_precede_integration(artifacts):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib)
    sims = make_sims(states, batch.models)
    group = ParallelSimulation(sims, batch)
    before = states[0].r.copy()
    states[1].box[0, 0] += .01
    with pytest.raises(ValueError, match="fixed cells"):
        group.run(1)
    cp.testing.assert_array_equal(states[0].r, before)
    assert all(s.step_count == 0 for s in sims)
    states[1].box[0, 0] -= .01
    # Use equal-size states to exercise an actual shared writable allocation.
    states = [make_states()[0] for _ in range(2)]
    batch = NEPBatch(path, states, library=lib)
    states[1].p = states[0].p
    sims = make_sims(states, batch.models)
    with pytest.raises(ValueError, match="overlap"):
        ParallelSimulation(sims, batch)


def test_observer_failure_locks_every_replica(artifacts):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib)
    sims = make_sims(states, batch.models)
    sims[0].attach(lambda sim: (_ for _ in ()).throw(RuntimeError("observer failed")))
    group = ParallelSimulation(sims, batch)
    with pytest.raises(RuntimeError, match="observer failed"):
        group.run(1)
    assert all(sim._failed for sim in sims)
    assert all(not model.results for model in batch.models)
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        group.run(1)
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sims[1].run(1)


def test_foreign_provider_and_lifecycle_overrides_are_rejected(artifacts, monkeypatch):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib)
    sims = make_sims(states, batch.models[::-1])
    with pytest.raises(ValueError, match="own NEPBatch"):
        ParallelSimulation(sims, batch)
    sims = make_sims(states, batch.models)
    monkeypatch.setattr(Simulation, 'step', lambda self: None)
    with pytest.raises(TypeError, match='lifecycle'):
        ParallelSimulation(sims, batch)


def test_empty_replica_graphs_and_cached_nondefault_stream(artifacts):
    from ase import Atoms
    path, lib = artifacts
    states = [State().from_atoms(Atoms('GaN', positions=[[0, 0, 0], [15, 15, 15]],
                                    cell=[40, 40, 40], pbc=True)) for _ in range(2)]
    batch = NEPBatch(path, states, library=lib)
    batch.compute()
    for model in batch.models:
        cp.testing.assert_array_equal(model.results['forces'], cp.zeros((2, 3)))
    with cp.cuda.Stream(non_blocking=True):
        with pytest.raises(ValueError, match='default stream'):
            batch.models[0].compute(states[0])
    with pytest.raises(RuntimeError, match='fresh unevaluated'):
        batch.rebind(states)


def test_overridden_neighbors_keep_checked_fallback_and_cannot_cross_replicas(artifacts):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib)
    source = batch.models[0].neighbor_list
    source.find_neighbor = lambda state: (cp.asarray([0], dtype=cp.int32),
        cp.asarray([state.N], dtype=cp.int32), cp.zeros((1, 3), dtype=cp.float64))
    with pytest.raises(ValueError, match='inside their trajectory'):
        batch.compute()
    assert all(not model.results for model in batch.models)


def test_thermostat_storage_cannot_be_shared(artifacts):
    path, lib = artifacts
    states = [make_states()[0] for _ in range(2)]
    batch = NEPBatch(path, states, library=lib)
    sims = make_sims(states, batch.models, 'nhc')
    group = ParallelSimulation(sims, batch)
    group.initialize()
    first = dict(states[0].iter_extensions())
    name, second = next(iter(states[1].iter_extensions()))
    field = next(k for k, value in vars(first[name]).items() if isinstance(value, cp.ndarray) and value.size)
    setattr(second, field, getattr(first[name], field))
    with pytest.raises(ValueError, match='extension storage'):
        group.run(1)
    assert all(sim.step_count == 0 for sim in sims)


def test_neighbor_services_cannot_be_shared_between_replicas(artifacts):
    from pydyn.neighbors import SharedNeighborList
    path, lib = artifacts
    states = [make_states()[0] for _ in range(2)]
    batch = NEPBatch(path, states, library=lib)
    SharedNeighborList.bind({f'replica-{i}': model for i, model in enumerate(batch.models)}, skin=.3)
    with pytest.raises(ValueError, match='trajectory-local neighbor service'):
        batch.compute()
    assert all(not model.results for model in batch.models)

def test_parallel_complete_checkpoints(artifacts, tmp_path):
    path, library = artifacts

    def create():
        states = make_states()
        batch = NEPBatch(path, states, library=library)
        sims = make_sims(states, batch.models, "nhc")
        return sims, ParallelSimulation(sims, batch)

    sims, group = create()
    files = [tmp_path / f"replica-{i}.npz" for i in range(len(sims))]
    for sim, filename in zip(sims, files):
        sim.checkpoint_every(3, filename)
    group.run(5)
    fresh, other = create()
    for sim, filename in zip(fresh, files):
        sim.restore_checkpoint(filename)
        assert sim.step_count == 3
    other.run(2)
    for actual, expected in zip(fresh, sims):
        assert actual.step_count == expected.step_count == 5
        for field in ("r", "p", "box"):
            cp.testing.assert_allclose(getattr(actual.state, field), getattr(expected.state, field),
                                       rtol=0, atol=1e-10)
