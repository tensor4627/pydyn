"""Exercise the optional static pyGAS resident route with physical GaN NEP."""

from hashlib import sha256
import os
from pathlib import Path

from ase.build import bulk
import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import MTTKNPT, Simulation
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel, NEPForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.state import State
from pygas.pydyn import PyGASForceModel, load_checkpoint, save_checkpoint
from pygas.runtime import BiasRuntime, SamplingConfig

from .models import PairMetaD, PairUmbrella
from .run_cuda import compare


@pytest.fixture(scope="module")
def nep_npt():
    model = os.environ.get("PYDYN_PAIRS_MODEL")
    library = os.environ.get("PYDYN_PAIRS_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY")
    pytest.importorskip("pydyn.dynamics._native_npt")
    pytest.importorskip("pydyn.dynamics._native_device")
    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3)
    momenta = np.random.default_rng(123).normal(0, 3., (len(atoms), 3))
    physical_id = "engineering GaN NEP " + sha256(Path(model).read_bytes()).hexdigest()

    def make(artifact, *, logs=None, mode="static", backend=None, weight=1.,
             retain_component_energy=False, debug_neighbor_checks=False):
        config = SamplingConfig(
            mode, tuple(map(int, atoms.numbers)), 1, 3.0, 64,
            log_interval=2, history_capacity=16,
            deposit_interval=2 if mode == "metad" else None,
        )
        state = State().from_atoms(atoms)
        state.p = cp.asarray(momenta)
        physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        neighbors = CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc)
        bias = PyGASForceModel(artifact, config, neighbors, backend=backend, log_dir=logs,
                              debug_neighbor_checks=debug_neighbor_checks)
        models = {"physical": physical, "bias": bias}
        SharedNeighborList.bind(models, skin=0.3)
        evaluator = ForceEvaluator.from_model(
            LinearCombinationForceModel(models, {"physical": 1., "bias": weight},
                                        retain_component_energy=retain_component_energy)
        )
        stress = TargetStress.constant(dict.fromkeys(("x", "y", "z"), 0.01), unit="GPa")
        context = SimulationContext(target_temp=300., constraints=[], target_stress=stress)
        ensemble = MTTKNPT(0.1, BarostatConfig.iso(1.), evaluator)
        return Simulation(state, context, 0.001, [], ensemble, hooks=[bias]), bias

    return make, physical_id


@pytest.fixture(scope="module")
def static_artifact(tmp_path_factory):
    target = tmp_path_factory.mktemp("resident-model") / "static.pt"
    torch.jit.script(PairUmbrella().double().eval()).save(str(target))
    return target


@pytest.fixture(params=("default", "shared-nondefault"))
def resident_stream(request):
    if request.param == "default":
        yield None
        return
    stream = cp.cuda.Stream(non_blocking=True)
    torch_stream = torch.cuda.ExternalStream(stream.ptr, device=torch.cuda.current_device())
    with stream, torch.cuda.stream(torch_stream):
        yield stream


def _prepare_resident(sim):
    api = pytest.importorskip("pydyn.dynamics.resident_api", reason="Requires the public resident adapter API")
    if api.RESIDENT_API_VERSION != 1:
        pytest.skip("This test exercises the v1 static TorchScript resident contract")
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    assert any("TorchScript" in name for name in report["native_fragments"]), report
    return sim._execution_plan.resident_execution.program


def _log_steps(bias):
    return np.loadtxt(bias.runtime.log_dir / "GASCVsteps.txt", dtype=int, ndmin=1).tolist()


def _observe_packets(sim, bias, first_log_step=0):
    events = []

    def check(driver):
        step = driver.step_count
        assert bias.runtime.last_step == step and bias.runtime.revision == step + 1
        assert _log_steps(bias) == list(range(first_log_step, step + 1, 2))
        evaluator = driver.ensemble.force_evaluator
        physical = evaluator.registry.default_model.components["physical"]
        properties = (POTENTIAL_ENERGY, FORCES, VIRIAL)
        calls = bias.runtime.model_calls
        total = evaluator.compute(driver.state, driver.conditions, properties)
        for prop in properties:
            cp.testing.assert_array_equal(total[prop], physical.results[prop] + bias.results[prop])
        assert bias.runtime.model_calls == calls
        events.append(step)

    sim.attach(check, interval=3)
    return events


@pytest.mark.parametrize("source", ("saved", "in-memory"))
def test_static_torchscript_resident_npt_and_checkpoint(nep_npt, static_artifact, source, tmp_path):
    make, physical_id = nep_npt
    artifact = static_artifact if source == "saved" else PairUmbrella().double().eval()
    ordinary, reference_bias = make(artifact, logs=tmp_path / "ordinary")
    resident, resident_bias = make(artifact, logs=tmp_path / "resident")
    reference_events = _observe_packets(ordinary, reference_bias)
    resident_events = _observe_packets(resident, resident_bias)
    native_program = _prepare_resident(resident)
    initialization_calls = resident_bias.runtime.model_calls
    assert initialization_calls == 1 and native_program.instruction_dispatches == 0

    ordinary.run(3)
    resident.run(3)
    compare((ordinary, reference_bias), (resident, resident_bias), exact=False)
    assert native_program.instruction_dispatches > 0 and native_program.force_calls > 0
    assert resident_bias.runtime.model_calls == initialization_calls + native_program.force_calls
    path = save_checkpoint(resident, tmp_path / "resident.pt", physical_id=physical_id)

    continued, continued_bias = make(artifact, logs=tmp_path / "continued")
    load_checkpoint(continued, path, physical_id=physical_id)
    compare((resident, resident_bias), (continued, continued_bias), exact=True)
    assert continued_bias.runtime.model_calls == 0
    continued_events = _observe_packets(continued, continued_bias, first_log_step=4)
    # A resident full-step packet can resume with either backend.
    if source == "saved":
        _prepare_resident(continued)
        assert continued_bias.runtime.model_calls == 0

    ordinary.run(3)
    resident.run(3)
    continued.run(3)
    compare((ordinary, reference_bias), (resident, resident_bias), exact=False)
    compare((resident, resident_bias), (continued, continued_bias), exact=False)
    assert reference_events == resident_events == [3, 6]
    assert continued_events == [6]
    assert _log_steps(reference_bias) == _log_steps(resident_bias) == [0, 2, 4, 6]
    assert _log_steps(continued_bias) == [4, 6]

    def log(name):
        return np.loadtxt(tmp_path / name / "GASCVlog.txt", ndmin=2)

    for target, reference in (("resident", "ordinary"), ("continued", "resident")):
        actual = log(target)
        np.testing.assert_allclose(actual, log(reference)[-len(actual):], rtol=0, atol=1e-9)


def test_resident_geometry_refresh_keeps_log_and_checkpoint_boundary(
    nep_npt, static_artifact, resident_stream, tmp_path,
):
    make, physical_id = nep_npt
    sim, bias = make(static_artifact, logs=tmp_path / "resident")
    probe = BiasRuntime(static_artifact, bias.runtime.config, device="cuda")
    before_edit = []

    def read_probe(driver):
        state = driver.state
        pairs = bias.neighbor_list.find_minimum_pairs(state)
        return probe.evaluate(*(torch.from_dlpack(value) for value in (state.r, state.box, pairs))).values

    def edit(driver):
        before_edit.append((bias.runtime.current["cv_now"].item(), bias.runtime.model_calls))
        driver.state.r[0, 0] += 0.05

    def verify_refresh(driver):
        if resident_stream is not None:
            assert resident_stream.ptr != 0
            assert cp.cuda.get_current_stream().ptr == resident_stream.ptr
            assert torch.cuda.current_stream().cuda_stream == resident_stream.ptr
        cached_forces = bias.results[FORCES]
        committed_forces = bias.runtime.current["forces"].clone()
        torch.testing.assert_close(torch.from_dlpack(cached_forces), committed_forces, rtol=0, atol=0)
        original = cached_forces[0, 0].copy()
        try:
            cached_forces[0, 0] += 1.0
            assert bool(cached_forces[0, 0] != original)
            torch.testing.assert_close(bias.runtime.current["forces"], committed_forces, rtol=0, atol=0)
        finally:
            cached_forces[0, 0] = original

        expected = read_probe(driver)
        cv_before, calls_before = before_edit[-1]
        assert cv_before != pytest.approx(expected["cv_now"].item(), abs=1e-9, rel=0)
        assert bias.runtime.model_calls == calls_before + 1
        assert _log_steps(bias) == [0, 2]
        last_logged_cv = np.loadtxt(bias.runtime.log_dir / "GASCVlog.txt", ndmin=2)[-1, 1]
        assert last_logged_cv == cv_before
        for name, reference in expected.items():
            torch.testing.assert_close(bias.runtime.current[name], reference, rtol=0, atol=1e-10)

    sim.attach(edit, interval=2)
    sim.attach(verify_refresh, interval=2)
    _prepare_resident(sim)
    sim.run(2)
    assert len(before_edit) == 1
    assert bias.runtime.last_step == sim.step_count == 2 and bias.runtime.revision == 3

    # Clear the plan after a second geometry edit at the public step boundary.
    sim.state.r[1, 1] += 0.06
    calls = bias.runtime.model_calls
    sim.prepare(optimize=False)
    assert bias.runtime.model_calls == calls + 1
    assert bias.runtime.last_step == sim.step_count == 2 and bias.runtime.revision == 3
    assert _log_steps(bias) == [0, 2]
    for name, reference in read_probe(sim).items():
        torch.testing.assert_close(bias.runtime.current[name], reference, rtol=0, atol=1e-10)
    restored, restored_bias = make(static_artifact)
    path = save_checkpoint(sim, tmp_path / "refreshed.pt", physical_id=physical_id)
    load_checkpoint(restored, path, physical_id=physical_id)
    compare((sim, bias), (restored, restored_bias), exact=True)


@pytest.mark.parametrize(
    ("mode", "options"),
    (
        pytest.param("static", {"backend": "eager"}, id="eager"),
        pytest.param("static", {"weight": 0.75}, id="nonunit"),
        pytest.param("metad", {}, id="metad"),
        pytest.param("static", {"retain_component_energy": True}, id="component-energies"),
        pytest.param("static", {"debug_neighbor_checks": True}, id="neighbor-debug"),
    ),
)
def test_ineligible_sampling_keeps_checked_hybrid(nep_npt, mode, options):
    make, _ = nep_npt
    artifact = PairMetaD() if mode == "metad" else PairUmbrella()
    ordinary, reference_bias = make(artifact, mode=mode, **options)
    hybrid, bias = make(artifact, mode=mode, **options)
    report = hybrid.prepare(backend="device")
    assert report["execution_type"] == "hybrid", report
    assert report["native_fragments"] and report["python_boundaries"], report
    assert hybrid._execution_plan.resident_execution is None
    ordinary.run(4)
    hybrid.run(4)
    compare((ordinary, reference_bias), (hybrid, bias), exact=False)
    assert bias.runtime.model_calls == 5 and bias.runtime.revision == 5
    assert bias.runtime.state["saved_cv_nums"].item() == (2 if mode == "metad" else 0)
