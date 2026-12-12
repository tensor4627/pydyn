"""Real CUDA checks. Run separately with --confcutdir=tests/gpu_checks."""
import copy

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

from hotpp.entrypoints.train import DefaultPara, get_model
from hotpp.utils import EnvPara
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel, OptimizedMiaoForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
from pydyn.state import State

PROPERTIES = (POTENTIAL_ENERGY, FORCES, VIRIAL)


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    # Actual short-range MiaoNet with deterministic engineering weights.
    settings = dict(ELEMENTS=[7, 31], ELEMENT_MODE="none", CONV_MODE="node_j",
                    EDGE_UPDATE_MODE="no_update", SHARE_RADIAL_PARA=False,
                    FLOAT_PRECISION=torch.float32)
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng():
        for name, value in settings.items():
            patch.setattr(EnvPara, name, value)
        torch.manual_seed(912)
        cfg = copy.deepcopy(DefaultPara)
        cfg.update(device="cpu", cutoff=5.)
        cfg["Model"].update(nEmbedding=16, nHidden=16, nLayer=3, maxRWay=2, maxOutWay=2,
                            tensorReadout="none")
        cfg["Model"]["RadialLayer"]["nHidden"] = [16, 16]
        cfg["Train"]["targetProp"] = ["energy", "forces", "virial"]
        model = get_model(cfg, [7, 31], 0., [-6.7, -1.9], 10., 3.)
        model.register_buffer("cutoff", torch.tensor(5.))
        model.register_buffer("all_elements", torch.tensor([7, 31]))
        path = tmp_path_factory.mktemp("miao") / "weights.pt"
        torch.save(model.float().eval().requires_grad_(False), path)
        yield path


def make(path, backend="fast", *, npt=False, bias=False, capacity=64, properties=PROPERTIES, **kwargs):
    atoms = Atoms(numbers=[31, 7, 7, 31], positions=[[.2, 0, 0], [13., .3, .2],
                  [.1, 1.7, .4], [4.9, .2, .3]], cell=[[14., .4, 0], [0, 13, .2], [0, 0, 12]], pbc=True)
    state = State().from_atoms(atoms)
    state.p = cp.asarray(np.random.default_rng(3).normal(size=(4, 3)))
    physical = OptimizedMiaoForceModel(
        SmallCellNeighborList(5.), model_file=path, backend=backend, runtime_properties=properties,
        compile_model=False, resident_edge_capacity=capacity, **kwargs)
    models = {"physical": physical}
    hooks = []
    if bias:
        from pygas.pydyn import PyGASForceModel
        from pygas.runtime import SamplingConfig
        from tests.gpu_checks.sampling.models import PairUmbrella
        config = SamplingConfig("static", tuple(map(int, atoms.numbers)), 1, 3., 16)
        models["bias"] = PyGASForceModel(PairUmbrella().double().eval(), config, SmallCellNeighborList(3.))
        hooks.append(models["bias"])
    SharedNeighborList.bind(models, skin=.3)
    evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(models) if bias else physical)
    if npt:
        stress = TargetStress.constant(dict.fromkeys("xyz", 0.01), unit="GPa")
        context = SimulationContext(target_temp=300., constraints=[], target_stress=stress)
        ensemble = MTTKNPT(0.1, BarostatConfig.iso(1.), evaluator)
    else:
        context = SimulationContext()
        ensemble = VelocityVerlet(evaluator)
    return Simulation(state, context, .0001, [], ensemble, hooks=hooks), physical


def prepare(sim):
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    assert any("HotPP" in name for name in report["native_fragments"])
    assert "NEP" not in str(report["native_fragments"])
    assert "NEP" not in str(report["readback_boundaries"])
    return sim._execution_plan.resident_execution


@pytest.mark.parametrize("backend", ["fast", "fused"])
def test_replay(weights, backend):
    sim, physical = make(weights, backend)
    native = prepare(sim)
    sim.run(4)
    assert native.program.hotpp_replays == native.program.force_calls == 5
    assert physical.runtime.captures == 0
    assert sim.step_count == native.program.committed_step == 4



def fp64(path, state):
    model = torch.load(path, map_location="cpu", weights_only=False).double()
    atoms = state.to_atoms()
    i, j, images = neighbor_list("ijS", atoms, 5., self_interaction=False)
    data = dict(atomic_number=torch.tensor(atoms.numbers), idx_i=torch.tensor(i, dtype=torch.long),
                idx_j=torch.tensor(j, dtype=torch.long), coordinate=torch.tensor(atoms.positions),
                offset=torch.tensor(images @ atoms.cell.array), n_atoms=torch.tensor([len(atoms)]),
                batch=torch.zeros(len(atoms), dtype=torch.long),
                scaling=torch.eye(3, dtype=torch.double)[None])
    outputs = model(data, ["energy", "forces", "virial"], create_graph=False)
    return {k: outputs[k + "_p"].detach().numpy() for k in ("energy", "forces", "virial")}, len(i)


@pytest.mark.parametrize("backend,table,compensated", [
    ("fast", False, False), ("fused", False, False), ("fused", "inline", False),
    ("flash", "inline", True), ("fused", False, True),
])
def test_geometry(weights, backend, table, compensated):
    sim, physical = make(weights, backend, radial_table=table, compensated=compensated)
    assert getattr(physical.runtime, "compensated", False) is compensated
    native = prepare(sim)
    counts = []
    for x in (4.9, 5.3, 2.6, 4.9):
        sim.state.r[3, 0] = x
        sim.state.box[0, 1] += .01
        sim.run(1)
        ref, edges = fp64(weights, sim.state)
        counts.append(edges)
        for field, name, tol in (("energy", "energy", 1e-4 * 4), ("physical_force", "forces", 1e-3),
                                 ("physical_virial", "virial", 1e-3 * 4)):
            actual = cp.asnumpy(native.arrays[field])
            np.testing.assert_allclose(actual, ref[name].reshape(actual.shape), rtol=0, atol=tol)
        # A diagnostic request uses its own graph and cannot invalidate the native one.
        physical.compute(sim.state, sim.conditions, PROPERTIES)
        cp.testing.assert_allclose(native.force, physical.results[FORCES], rtol=0, atol=1e-5)
    assert len(set(counts)) > 1
    assert native.program.hotpp_replays == 8


def test_compensated_restart_and_plan_identity(weights, tmp_path):
    sim, physical = make(weights, "flash", compensated=True, radial_table="inline")
    native = prepare(sim)
    sim.run(2)
    path = sim.save_checkpoint(tmp_path / "flash.npz")
    fresh, _ = make(weights, "flash", compensated=True, radial_table="inline")
    fresh.restore_checkpoint(path)
    prepare(fresh)
    fresh.run(1)
    sim.run(1)
    cp.testing.assert_allclose(sim.state.r, fresh.state.r, atol=1e-10, rtol=0)
    cp.testing.assert_allclose(sim.state.p, fresh.state.p, atol=1e-8, rtol=0)
    other, default = make(weights, "flash", radial_table="inline")
    assert "compensated" not in default.checkpoint_identity()
    assert physical.physical_id != default.physical_id
    with pytest.raises(ValueError, match="mismatch"):
        other.restore_checkpoint(path)
    calls = native.program.hotpp_replays
    physical.runtime.compensated = False
    with pytest.raises(RuntimeError, match="configuration changed"):
        sim.run(1)
    assert native.program.hotpp_replays == calls
    with pytest.raises(ValueError, match="compensated"):
        physical.checkpoint_identity()


def test_compensated_requires_explicit_flash_backend(weights):
    with pytest.raises(ValueError, match="compensated"):
        make(weights, compensated=True)
    with pytest.raises(TypeError, match="compensated"):
        make(weights, "flash", compensated="false")


@pytest.mark.parametrize("biased", [False, True])
def test_npt_checkpoint(weights, tmp_path, biased):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, torch.cuda.stream(torch.cuda.ExternalStream(stream.ptr)):
        sim, _ = make(weights, "fused", npt=True, bias=biased)
        path = tmp_path / "hotpp.npz"
        sim.checkpoint_every(3, path)
        native = prepare(sim)
        sim.run(5)
        assert native.program.hotpp_replays == 6
        other, _ = make(weights, "fused", npt=True, bias=biased)
        other.restore_checkpoint(path)
        assert other.step_count == 3 and other._execution_plan is None
        resumed = prepare(other)
        other.run(2)
        assert resumed.program.hotpp_replays == 3
        for field in ("r", "p", "box"):
            cp.testing.assert_allclose(getattr(sim.state, field), getattr(other.state, field), rtol=0, atol=1e-11)
        if biased:
            assert sim.hooks[0].runtime.last_step == other.hooks[0].runtime.last_step == 5
            for key, value in sim.hooks[0].runtime.current.items():
                torch.testing.assert_close(value, other.hooks[0].runtime.current[key], rtol=0, atol=1e-11)
        changed, _ = make(weights, "fast", npt=True, bias=biased)
        with pytest.raises(ValueError, match="backend"):
            changed.restore_checkpoint(path)


def test_overflow_and_lock(weights):
    sim, _ = make(weights, capacity=10)
    native = prepare(sim)
    sim.run(1)
    sim.state.r[3, 0] = 2.1
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        sim.run(1)
    assert sim.step_count == native.program.committed_step == 1
    assert native.program.hotpp_replays == 2
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()


def test_method_override_and_mutated_weights(weights):
    sim, physical = make(weights)
    physical.compute_fresh = lambda *args: None
    assert sim.prepare(backend="device")["execution_type"] != "resident"
    del physical.compute_fresh
    native = prepare(sim)
    next(physical.model.parameters()).add_(1.)
    with pytest.raises(RuntimeError, match="configuration changed"):
        sim.run(1)
    assert native.program.hotpp_replays == 0


def test_no_virial_multiple_images_and_checked_trajectory(weights):
    # Shorter than twice the physical cutoff: directed image multiplicity matters.
    args = dict(properties=(POTENTIAL_ENERGY, FORCES), capacity=256)
    sim, physical = make(weights, **args)
    checked, _ = make(weights, **args)
    for driver in (sim, checked):
        driver.state.box[:] = cp.diag(cp.asarray([4.2, 6., 7.]))
        driver.state.r[1, 0] = 3.
    native = prepare(sim)
    checked.run(4)
    sim.run(4)
    assert native.program.hotpp_replays == 5
    assert physical.runtime.captures == 0
    ref, edges = fp64(weights, sim.state)
    assert edges > sim.state.N * (sim.state.N - 1)
    np.testing.assert_allclose(cp.asnumpy(native.force), ref["forces"], rtol=0, atol=1e-3)
    cp.testing.assert_allclose(sim.state.p, checked.state.p, rtol=0, atol=1e-5)
    cp.testing.assert_allclose(sim.state.r, checked.state.r, rtol=0, atol=1e-8)
