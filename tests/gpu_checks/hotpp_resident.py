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
    return _save_weights(tmp_path_factory.mktemp("miao"), 16)


@pytest.fixture(scope="module")
def native_weights(tmp_path_factory):
    return _save_weights(tmp_path_factory.mktemp("miao"), 64)


def _save_weights(directory, width):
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
        cfg["Model"].update(nEmbedding=width, nHidden=width, nLayer=3, maxRWay=2, maxOutWay=2,
                            tensorReadout="none")
        cfg["Model"]["RadialLayer"]["nHidden"] = [16, 16]
        cfg["Train"]["targetProp"] = ["energy", "forces", "virial"]
        model = get_model(cfg, [7, 31], 0., [-6.7, -1.9], 10., 3.)
        # Training checkpoints can store the scalar cutoff as FP64 metadata.
        model.register_buffer("cutoff", torch.tensor(5., dtype=torch.float64 if width == 64 else torch.float32))
        model.register_buffer("all_elements", torch.tensor([7, 31]))
        path = directory / "weights.pt"
        torch.save(model.eval().requires_grad_(False), path)
        return path


def make(path, backend="fast", *, npt=False, bias=False, capacity=64, properties=PROPERTIES,
         compile_model=False, **kwargs):
    atoms = Atoms(numbers=[31, 7, 7, 31], positions=[[.2, 0, 0], [13., .3, .2],
                  [.1, 1.7, .4], [4.9, .2, .3]], cell=[[14., .4, 0], [0, 13, .2], [0, 0, 12]], pbc=True)
    state = State().from_atoms(atoms)
    state.p = cp.asarray(np.random.default_rng(3).normal(size=(4, 3)))
    physical = OptimizedMiaoForceModel(
        SmallCellNeighborList(5.), model_file=path, backend=backend, runtime_properties=properties,
        compile_model=compile_model, resident_edge_capacity=capacity, **kwargs)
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


@pytest.mark.parametrize("backend", ["fast", "fused", "flash", "auto"])
def test_replay(weights, backend):
    sim, physical = make(weights, backend)
    native = prepare(sim)
    assert not native.hotpp.bridge
    if backend == "auto":
        assert physical.runtime.backend == "flash"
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


def _native_case(path, *, radial_table="inline", **kwargs):
    return make(path, "native_cuda", radial_table=radial_table, **kwargs)


def _check_native_packet(weights, state, packet):
    ref, edges = fp64(weights, state)
    for field, key, tol in ((POTENTIAL_ENERGY, "energy", 1e-4 * state.N),
                            (FORCES, "forces", 1e-3), (VIRIAL, "virial", 1e-3 * state.N)):
        actual = packet[field]
        assert actual.dtype == cp.float64
        np.testing.assert_allclose(cp.asnumpy(actual), ref[key].reshape(actual.shape), rtol=0, atol=tol)
    return edges


@pytest.mark.parametrize("compensated", [False, True])
@pytest.mark.parametrize("table", [False, "inline"])
def test_native_cuda_checked(native_weights, compensated, table):
    sim, p = _native_case(native_weights, compensated=compensated, radial_table=table,
                           publish_fresh_cache=True)
    assert p.runtime.native.radial_table == p.checkpoint_identity()["radial_table"] == table
    evaluator = ForceEvaluator.from_model(p)
    state = sim.state
    assert p.runtime.backend == "native_cuda" and p.runtime.compensated is compensated
    assert p.checkpoint_identity().get("compensated", False) is compensated
    packet = evaluator.compute(state, sim.conditions, PROPERTIES)
    original = {key: value.copy() for key, value in packet.items()}
    _check_native_packet(native_weights, state, packet)
    evaluator.compute(state, sim.conditions, PROPERTIES)
    assert p.evaluation_count == 1
    state.r[3, 0] = 2.6
    state.box[0, 1] += .08
    moved = evaluator.compute_fresh(state, sim.conditions, PROPERTIES)
    _check_native_packet(native_weights, state, moved)
    evaluator.compute(state, sim.conditions, PROPERTIES)
    assert p.evaluation_count == 2
    state.atomic_number[0] = 7
    _check_native_packet(native_weights, state, evaluator.compute(state, sim.conditions, PROPERTIES))
    assert p.evaluation_count == 3
    for key in packet:
        cp.testing.assert_array_equal(packet[key], original[key])
    p.runtime.compensated = not compensated
    with pytest.raises(ValueError, match="compensated"):
        p.checkpoint_identity()
    with pytest.raises(ValueError, match="compensated"):
        evaluator.compute(state, sim.conditions, PROPERTIES)


def test_native_cuda_checked_config(native_weights):
    _, p = make(native_weights, "native_cuda")
    assert p.runtime.native.radial_table is False
    assert p.checkpoint_identity()["radial_table"] is False
    assert p.runtime.compensated is False
    for value in (True, 0, None):
        with pytest.raises(ValueError, match="radial_table"):
            make(native_weights, "native_cuda", radial_table=value)
    for table in (False, "inline"):
        with pytest.raises(ValueError, match="fuse_radial"):
            _native_case(native_weights, radial_table=table, fuse_radial=True)
    p.runtime.native.radial_table = "inline"
    with pytest.raises(ValueError, match="radial_table"):
        p.checkpoint_identity()


@pytest.mark.parametrize("table", [False, "inline"])
def test_native_cuda_replay_lifetime(native_weights, table):
    sim, p = _native_case(native_weights, radial_table=table, capacity_multiple=1, capacity_factor=1.)
    p.compute(sim.state, sim.conditions, PROPERTIES)
    observer = p.runtime.native
    plan = prepare(sim)
    private = plan.hotpp.replay.graph
    handle = private.raw_cuda_graph_exec()
    assert private is not observer and handle != observer.raw_cuda_graph_exec()
    assert private.radial_table == observer.radial_table == table
    assert plan.hotpp.replay.runtime.model is p.runtime.model
    assert private.inputs["coordinate"].data_ptr() != observer.inputs["coordinate"].data_ptr()
    counts = []
    for x in (4.9, 5.3, 2.6, 4.9):
        sim.state.r[3, 0] = x
        sim.state.box[0, 1] += .01
        sim.run(1)
        counts.append(_check_native_packet(native_weights, sim.state, {
            POTENTIAL_ENERGY: plan.arrays["energy"], FORCES: plan.force,
            VIRIAL: plan.arrays["physical_virial"]}))
        p.compute(sim.state, sim.conditions, PROPERTIES)
        cp.testing.assert_allclose(plan.force, p.results[FORCES], rtol=0, atol=1e-5)
        assert private.raw_cuda_graph_exec() == handle
    assert len(set(counts)) > 1 and observer.captures > 1 and private.captures == 1
    assert plan.program.hotpp_replays == 8


@pytest.mark.parametrize("table", [False, "inline"])
def test_native_cuda_restart_stream_and_identity(native_weights, tmp_path, table):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, torch.cuda.stream(torch.cuda.ExternalStream(stream.ptr)):
        sim, p = _native_case(native_weights, npt=True, radial_table=table)
        plan = prepare(sim)
        sim.run(2)
        path = sim.save_checkpoint(tmp_path / "native.npz")
        restored, _ = _native_case(native_weights, npt=True, radial_table=table)
        restored.restore_checkpoint(path)
        assert restored._execution_plan is None and restored.step_count == 2
        resumed = prepare(restored)
        assert resumed.hotpp.replay.graph.raw_cuda_graph_exec() != plan.hotpp.replay.graph.raw_cuda_graph_exec()
        restored.run(1)
        sim.run(1)
        for field in ("p", "r", "box"):
            cp.testing.assert_allclose(getattr(sim.state, field), getattr(restored.state, field),
                                       rtol=0, atol=1e-8)
        opposite = "inline" if table is False else False
        for backend, flag, radial in (("flash", False, table), ("native_cuda", True, table),
                                      ("native_cuda", False, opposite)):
            other, changed = make(native_weights, backend, npt=True, radial_table=radial, compensated=flag)
            assert changed.physical_id != p.physical_id
            with pytest.raises(ValueError, match="mismatch"):
                other.restore_checkpoint(path)
        calls = plan.program.hotpp_replays
        p.runtime.compensated = True
        with pytest.raises(RuntimeError, match="configuration changed"):
            sim.run(1)
        assert plan.program.hotpp_replays == calls


def test_native_cuda_invalidated_private_graph(native_weights):
    sim, physical = _native_case(native_weights, capacity=10)
    plan = prepare(sim)
    # Deliberately misuse the private owner to resize its graph. A stale
    # executable in the native operator loop must not be launched.
    sim.state.r[3, 0] = 2.1
    rt = plan.hotpp.replay.runtime
    rt(physical._build_input(sim.state))
    assert rt.captures == 2
    with pytest.raises(RuntimeError, match="private native_cuda graph changed"):
        sim.run(1)
    assert plan.program.hotpp_replays == 0


def test_native_cuda_bridge_selection():
    from types import SimpleNamespace
    from pydyn.dynamics._hotpp_resident import select_bridge

    new = SimpleNamespace(hotpp_native_bridge_abi=1,
                          ResidentProgram=SimpleNamespace(enable_hotpp_native_bridge=True))
    provider = SimpleNamespace(runtime=SimpleNamespace(backend="native_cuda"), native_bridge=True)
    assert select_bridge(new, provider, 0)[0]
    assert not select_bridge(new, provider, 1)[0]
    assert not select_bridge(SimpleNamespace(hotpp_replay_abi=1), provider, 0)[0]
    provider.native_bridge = False
    assert not select_bridge(new, provider, 0)[0]
    provider.runtime.backend = "flash"
    provider.native_bridge = True
    assert not select_bridge(new, provider, 0)[0]


def _bridged(weights, **kwargs):
    from pydyn.dynamics import _native_device
    if getattr(_native_device, "hotpp_native_bridge_abi", None) != 1:
        pytest.skip("requires optional native_cuda bridge ABI 1")
    sim, provider = _native_case(weights, **kwargs)
    report = sim.prepare(backend="device")
    plan = sim._execution_plan.resident_execution
    assert report["execution_type"] == "resident" and report["hotpp_native_bridge_reason"], report
    assert report["hotpp_native_bridge"] == plan.program.hotpp_native_bridge == provider.native_bridge
    return sim, provider, plan


def test_native_cuda_bridge_differential(native_weights):
    sim, provider, bridge = _bridged(native_weights)
    old, _, plain = _bridged(native_weights, native_bridge=False)
    for x in (4.9, 2.6, 5.3, 4.9):
        for s in (sim, old):
            s.state.r[3, 0] = x
            s.state.box[0, 1] += .01
            s.run(1)
        for field in ("energy", "physical_force", "physical_virial", "force", "virial"):
            cp.testing.assert_allclose(bridge.arrays[field], plain.arrays[field], rtol=0, atol=1e-5)
        for key in ("idx_i", "idx_j", "offset"):
            torch.testing.assert_close(bridge.hotpp.replay.inputs[key], plain.hotpp.replay.inputs[key],
                                       atol=1e-6 if key == "offset" else 0, rtol=0)
        assert bridge.arrays["force"].data.ptr != bridge.arrays["physical_force"].data.ptr
        assert bridge.arrays["virial"].data.ptr != bridge.arrays["physical_virial"].data.ptr
    assert bridge.program.hotpp_count_readbacks == 0
    assert plain.program.hotpp_count_readbacks == plain.program.hotpp_replays > 0
    assert bridge.program.hotpp_replays == plain.program.hotpp_replays
    provider.native_bridge = False
    with pytest.raises(RuntimeError, match="configuration changed"):
        sim.run(1)


@pytest.mark.parametrize("bridge", [False, True])
def test_native_geometry_precision(native_weights, bridge):
    sim, _, plan = _bridged(native_weights, native_bridge=bridge)
    sim.state.r[0, 0] += 2.**-34
    sim.state.box[0, 1] += 2.**-33
    sim.run(1)
    graph = plan.hotpp.replay.graph
    dtype = getattr(graph, "geometry_dtype", torch.float32)
    if hasattr(graph, "geometry_dtype"):
        assert dtype == torch.float64
    inputs = graph.inputs
    assert inputs["coordinate"].dtype == inputs["offset"].dtype == dtype
    torch.testing.assert_close(inputs["coordinate"], torch.from_dlpack(sim.state.r).to(dtype),
                               rtol=0, atol=0)
    edge = (inputs["idx_i"] == 0) & (inputs["idx_j"] == 1)
    assert edge.sum().item() == 1
    torch.testing.assert_close(inputs["offset"][edge][0], -torch.from_dlpack(sim.state.box)[0].to(dtype),
                               rtol=0, atol=0)


def test_native_cuda_bridge_candidate_bound(native_weights):
    # The 2 -> 3 separation is just beyond cutoff but inside cutoff + skin.
    # Ten directed candidates, eight physical edges, exactly eight slots.
    sim, _, plan = _bridged(native_weights, capacity=8)
    sim.run(1)
    assert plan.neighbors.candidates()[0].numel() > 8
    assert plan.program.hotpp_count_readbacks == plan.program.hotpp_replays == 2
    before = {k: t.clone() for k, t in plan.hotpp.replay.inputs.items()}
    sim.state.r[3, 0] = 2.1
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        sim.run(1)
    assert plan.program.hotpp_replays == 2
    for k, t in before.items():
        assert torch.equal(t, plan.hotpp.replay.inputs[k])


@pytest.mark.parametrize("field,value,error", [
    ("p", float("nan"), "momenta"), ("m", float("inf"), "masses"),
    ("m", 0., "Masses must be positive"), ("r", float("nan"), "Geometry must be finite"),
])
def test_native_cuda_bridge_rejects_invalid_state(native_weights, field, value, error):
    sim, _, plan = _bridged(native_weights)
    getattr(sim.state, field).reshape(-1)[-1] = value
    cp.cuda.get_current_stream().synchronize()
    with pytest.raises((RuntimeError, ValueError), match=error):
        plan.program.run(1, 0, 0.)
    assert plan.program.hotpp_replays == plan.program.committed_step == 0
    with pytest.raises(RuntimeError, match="fresh restoration"):
        plan.program.run(1, 0, 0.)


def test_native_cuda_bridge_output_status():
    from pydyn.dynamics._hotpp_resident import add_kernels

    kernels = {}
    add_kernels(kernels, native_bridge=True)
    n = 97
    force = cp.zeros((n, 3), dtype=cp.float32)
    virial = cp.zeros((3, 3), dtype=cp.float32)
    energy = cp.zeros((), dtype=cp.float64)
    flag = cp.zeros((), dtype=cp.int32)
    pos, box = cp.zeros((n, 3)), cp.eye(3)
    targets = [cp.empty(shape) for shape in ((), pos.shape, box.shape, pos.shape, box.shape,
                                              pos.shape, box.shape)]
    for bits in (0, 1, 2, 4, 7):
        flag.fill(0)
        for mask, data in ((1, energy), (2, force), (4, virial)):
            data.reshape(-1)[-1] = float("nan") if bits & mask else 0.
        kernels["hotpp_publish"]((2,), (256,),
            (np.int64(n), energy, force, virial, *targets[:5], pos, box, *targets[5:], flag))
        assert flag.item() == bits


def test_native_cuda_cell_cache_selection():
    from types import SimpleNamespace
    from pydyn.dynamics._hotpp_resident import select_cell_cache

    provider = SimpleNamespace(native_cell_cache=True)
    legacy = SimpleNamespace(hotpp_native_bridge_abi=1)
    assert not select_cell_cache(legacy, provider, True)[0]
    current = SimpleNamespace(hotpp_cell_cache_abi=1,
                              ResidentProgram=SimpleNamespace(enable_hotpp_cell_cache=True))
    assert select_cell_cache(current, provider, True)[0]
    assert not select_cell_cache(current, provider, False)[0]
    provider.native_cell_cache = False
    assert not select_cell_cache(current, provider, True)[0]


def _cell_cache_case(weights, enabled):
    from pydyn.dynamics import _native_device
    if getattr(_native_device, "hotpp_cell_cache_abi", None) != 1:
        pytest.skip("requires optional HotPP cell cache ABI 1")
    sim, provider = _native_case(weights, native_cell_cache=enabled)
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident" and report["hotpp_native_bridge"], report
    plan = sim._execution_plan.resident_execution
    assert report["hotpp_cell_cache_abi"] == 1 and report["hotpp_cell_cache_reason"]
    assert report["hotpp_cell_cache"] == plan.program.hotpp_cell_cache == enabled
    return sim, provider, plan


def test_native_cuda_cell_cache_moving_rebuild_and_strain(native_weights):
    sim, provider, cached = _cell_cache_case(native_weights, True)
    other, _, plain = _cell_cache_case(native_weights, False)
    counts = []
    # One ULP must invalidate cell metadata. Keeping the same deformed box
    # must still compare displacement against the correct build-time geometry.
    for step, x in enumerate((4.9, 2.6, 2.61, 2.62, 5.3, 4.9)):
        for driver in (sim, other):
            driver.state.r[3, 0] = x
            if step == 2:
                driver.state.box[2, 2] = np.nextafter(12., np.inf)
            if step == 4:
                driver.state.box[0, 1] += .1
            driver.run(1)
        assert cached.program.hotpp_cell_refreshes == 1 + (step >= 2) + (step >= 4)
        assert cached.program.hotpp_cell_hits + cached.program.hotpp_cell_refreshes == cached.neighbors.refresh_count
        assert cached.neighbors.rebuild_count == plain.neighbors.rebuild_count
        for field in ("energy", "physical_force", "physical_virial"):
            cp.testing.assert_allclose(cached.arrays[field], plain.arrays[field], rtol=0, atol=1e-5)
        counts.append(_check_native_packet(native_weights, sim.state, {
            POTENTIAL_ENERGY: cached.arrays["energy"], FORCES: cached.force,
            VIRIAL: cached.arrays["physical_virial"]}))
    assert cached.program.hotpp_cell_hits > 0 and cached.neighbors.rebuild_count > 1
    assert len(set(counts)) > 1
    assert plain.program.hotpp_cell_hits == plain.program.hotpp_cell_refreshes == 0
    provider.native_cell_cache = False
    with pytest.raises(RuntimeError, match="configuration changed"):
        sim.run(1)


@pytest.mark.parametrize("field,value,error", [
    ("r", float("inf"), "Geometry must be finite"),
    ("box", float("nan"), "Geometry must be finite"),
    ("box", -1., "right-handed"),
])
def test_native_cuda_cell_cache_rejects_bad_geometry(native_weights, field, value, error):
    sim, _, plan = _cell_cache_case(native_weights, True)
    sim.run(1)
    assert plan.program.hotpp_cell_hits > 0
    before = (plan.program.hotpp_replays, plan.program.hotpp_cell_hits, plan.program.hotpp_cell_refreshes)
    getattr(sim.state, field).reshape(-1)[-1] = value
    cp.cuda.get_current_stream().synchronize()
    with pytest.raises((RuntimeError, ValueError), match=error):
        plan.program.refresh(sim.step_count, sim.time)
    assert before == (plan.program.hotpp_replays, plan.program.hotpp_cell_hits, plan.program.hotpp_cell_refreshes)
    with pytest.raises(RuntimeError, match="fresh restoration"):
        plan.program.run(1, sim.step_count, sim.time)


def test_native_cuda_overflow_and_lock(native_weights):
    sim, _ = _native_case(native_weights, capacity=10)
    plan = prepare(sim)
    sim.run(1)
    sim.state.r[3, 0] = 2.1
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        sim.run(1)
    assert sim.step_count == plan.program.committed_step == 1
    assert plan.program.hotpp_replays == 2
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()
