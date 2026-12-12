"""Real CUDA/autograd checks; run independently of tests/conftest.py."""
import copy
from hashlib import sha256
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn import State, SimulationContext
from pydyn.constants import Constants
from pydyn.state import SpinExtension
from pydyn.forces import EagerSOCMiaoForceModel, ForceEvaluator
from pydyn.forces.checkpoint import model_identity
from pydyn.forces.properties import MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES
from pydyn.dynamics import Simulation, SpinLLG
from pydyn.dynamics.ensembles.spin import SIBSpinOp
from pydyn.neighbors import SmallCellNeighborList

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Torch required")


def state_for():
    return State(r=cp.asarray([[0., 0., 0.], [1., .2, 0.], [0., 0., 1.]]),
                 p=cp.zeros((3, 3)), m=cp.ones(3), box=cp.eye(3) * 8,
                 atomic_number=cp.asarray([26, 26, 13]), pbc=cp.zeros(3, dtype=bool),
                 extensions=[SpinExtension(cp.asarray([[1., 0., 0.], [2., 0., 0.], [0., 0., 0.]]))])


class AnalyticSOC(torch.nn.Module):
    """Complete raw gradient has radial and constant components."""
    cutoff = 3.

    def __init__(self, radial=.0007):
        super().__init__()
        self.radial = torch.nn.Parameter(torch.tensor(radial))
        self.register_buffer("field", torch.tensor([0., 0., .001]))
        self.calls = 0

    def forward(self, data, properties, create_graph=False):
        assert properties == ["energy", "magnetic_forces"] and not create_graph
        assert "cached_derived" not in data
        assert data["spin"].is_leaf and data["spin"].requires_grad
        assert data["coordinate"].dtype == data["spin"].dtype == torch.float32
        self.calls += 1
        data["cached_derived"] = True
        m = data["spin"]
        active = (data["atomic_number"] == 26)[:, None]
        energy = torch.sum(active * (.5 * self.radial * m**2 - m * self.field)).reshape(1)
        force, = torch.autograd.grad(energy.sum(), m, create_graph=create_graph)
        data["energy_p"], data["magnetic_forces_p"] = energy, -force
        return data


def evaluate(provider, state):
    provider.compute(state, SimulationContext())
    return provider.results.copy()


def adapter(model=None):
    return EagerSOCMiaoForceModel(SmallCellNeighborList(3.), AnalyticSOC() if model is None else model)


def test_file_backed_soc_checkpoint_uses_loaded_artifact(tmp_path):
    model_path = tmp_path / "soc.pt"
    matching_path = tmp_path / "same-model.pt"
    checkpoint = tmp_path / "latest.npz"
    torch.save(AnalyticSOC(), model_path)
    matching_path.write_bytes(model_path.read_bytes())

    def configured(path):
        force = EagerSOCMiaoForceModel(SmallCellNeighborList(3.0), model_file=path)
        sim = Simulation(
            state_for(), SimulationContext(target_temp=300.0), 0.001, [],
            SpinLLG(ForceEvaluator.from_model(force)),
        )
        return sim, force

    cp.random.seed(2026)
    control, _ = configured(matching_path)
    control.run(4)

    cp.random.seed(2026)
    partial, force = configured(model_path)
    partial.run(2)
    expected = sha256(matching_path.read_bytes()).hexdigest()
    torch.save(AnalyticSOC(radial=.04), model_path)
    assert model_identity(force)["configuration"]["weights"]["artifact_sha256"] == expected
    partial.save_checkpoint(checkpoint)

    wrong, _ = configured(model_path)
    with pytest.raises(ValueError, match="artifact_sha256"):
        wrong.restore_checkpoint(checkpoint)

    resumed, _ = configured(matching_path)
    resumed.restore_checkpoint(checkpoint)
    resumed.run(2)
    assert resumed.step_count == control.step_count == 4
    assert resumed.time == control.time
    cp.testing.assert_array_equal(resumed.state.spin.vector, control.state.spin.vector)


def test_full_raw_gradient_freezing_fresh_graph_and_independent_storage():
    original = AnalyticSOC().cuda()
    original.train()
    a, b, state = adapter(original), adapter(original), state_for()
    assert original.training and original.radial.requires_grad
    assert not a.model.training and not any(p.requires_grad for p in a.model.parameters())
    state.spin.vector[:2] *= .7  # fixed nominal mu must survive off-sphere input
    m = state.spin.spins.copy()
    with torch.inference_mode():
        first = evaluate(a, state)
    expected = cp.asarray([0., 0., .001], dtype=cp.float32).astype(cp.float64) - float(a.model.radial) * m
    expected[2] = 0
    cp.testing.assert_allclose(first[MAGNETIC_FORCES], expected, rtol=2e-7, atol=1e-10)
    cp.testing.assert_allclose(first[SPIN_TORQUES], state.spin.magnitude[:, None] * expected, rtol=2e-7, atol=2e-10)
    # The radial gradient is retained rather than projected before SIB.
    assert float(first[MAGNETIC_FORCES][0, 0]) != 0.
    old = first[MAGNETIC_FORCES].copy()
    state.spin.vector[0, 1] = .3
    second = evaluate(a, state)
    state.spin.vector[0, 1] = 0
    third = evaluate(a, state)
    assert a.evaluation_count == a.model.calls == 3
    cp.testing.assert_array_equal(first[MAGNETIC_FORCES], old)
    cp.testing.assert_array_equal(third[MAGNETIC_FORCES], old)
    assert float(second[MAGNETIC_FORCES][0, 1]) != 0
    assert first[MAGNETIC_FORCES].data.ptr != third[MAGNETIC_FORCES].data.ptr
    assert a.model.radial.data_ptr() != original.radial.data_ptr() != b.model.radial.data_ptr()
    with torch.no_grad():
        a.model.radial.fill_(.002)
    assert float(b.model.radial) == float(original.radial)
    assert original.calls == 0
    assert original.radial.grad is None


def test_changed_geometry_model_parameters_and_cross_stream_handoff():
    state, provider = state_for(), adapter()
    with cp.cuda.Stream(non_blocking=True) as stream:
        state.spin.vector[0, 2] = .1
        out = evaluate(provider, state)
        stream.synchronize()
    expected_z = float(provider.model.field[2]) - .1 * float(provider.model.radial)
    assert float(out[MAGNETIC_FORCES][0, 2]) == pytest.approx(expected_z, abs=1e-10)
    state.r[1, 0] = 1.5
    state.box[0, 0] = 9.
    with torch.no_grad():
        provider.model.field[2] *= 2
    new = evaluate(provider, state)
    assert float(new[MAGNETIC_FORCES][0, 2]) > float(out[MAGNETIC_FORCES][0, 2])
    cp.testing.assert_array_equal(state.spin.spins[2], cp.zeros(3))


def test_failures_clear_packet_and_checked_neighbor_contract():
    provider, state = adapter(), state_for()
    evaluate(provider, state)
    state.spin.vector[0, 0] = cp.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate(provider, state)
    assert provider.results == {}
    state.spin.vector[0, 0] = 1
    with torch.no_grad():
        provider.model.field[0] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        evaluate(provider, state)
    assert provider.results == {}
    neighbor = SmallCellNeighborList(2.)
    short = EagerSOCMiaoForceModel(neighbor, AnalyticSOC())
    with pytest.raises(ValueError, match="cutoff"):
        evaluate(short, state)
    neighbor.list_type = "half"
    with pytest.raises(ValueError, match="full"):
        EagerSOCMiaoForceModel(neighbor, AnalyticSOC())
    with pytest.raises(ValueError, match="markers need zero"):
        evaluate(EagerSOCMiaoForceModel(SmallCellNeighborList(3.), AnalyticSOC(), magnetic_mask=cp.ones(3, dtype=bool)), state)


def test_larger_neighbor_packet_keeps_order_and_distinct_periodic_images():
    class InspectEdges(AnalyticSOC):
        def forward(self, data, properties, create_graph=False):
            self.edges = tuple(
                data[name].cpu().numpy() for name in ("idx_i", "idx_j", "offset")
            )
            self.edge_count = int(data["n_edges"].item())
            return super().forward(data, properties, create_graph=create_graph)

    state = state_for()
    state.box[0, 0] = 3.5
    state.pbc[0] = True
    state.r[2, 2] = 3.0
    packet = SmallCellNeighborList(4.).find_neighbor(state)
    original = tuple(value.copy() for value in packet)
    exact = SmallCellNeighborList(3.).find_neighbor(state)
    assert packet[0].size > exact[0].size
    assert int(cp.count_nonzero((exact[0] == 0) & (exact[1] == 1))) == 2
    assert int(cp.count_nonzero((packet[0] == 0) & (packet[1] == 2))) > 0
    assert not bool(cp.any((exact[0] == 0) & (exact[1] == 2)))

    neighbor = SimpleNamespace(list_type="full", cutoff=4., find_neighbor=lambda _: packet)
    provider = EagerSOCMiaoForceModel(neighbor, InspectEdges())
    evaluate(provider, state)
    assert provider.model.edge_count == exact[0].size
    for actual, expected in zip(provider.model.edges, exact):
        np.testing.assert_array_equal(actual, cp.asnumpy(expected))
    for actual, expected in zip(packet, original):
        cp.testing.assert_array_equal(actual, expected)


def integrate(model, *, alpha=0., dt=.001, steps=4):
    state, provider = state_for(), adapter(model)
    nominal, geometry = state.spin.magnitude.copy(), state.r.copy()
    evaluator = ForceEvaluator.from_model(provider)
    compute, lengths = evaluator.compute, []
    def checked(current, context, properties=None):
        cp.testing.assert_array_equal(current.spin.magnitude, nominal)
        lengths.append(cp.linalg.norm(current.spin.vector[:2], axis=1).copy())
        return compute(current, context, properties)
    evaluator.compute = checked
    op = SIBSpinOp(evaluator, alpha_t=alpha)
    for _ in range(steps):
        op.apply(state, SimulationContext(target_temp=0.), dt)
    assert provider.evaluation_count == 2 * steps
    cp.testing.assert_allclose(cp.linalg.norm(state.spin.vector[:2], axis=1), 1., atol=2e-15)
    cp.testing.assert_array_equal(state.spin.spins[2], cp.zeros(3))
    cp.testing.assert_array_equal(state.r, geometry)
    assert bool(cp.all(cp.isfinite(state.spin.vector)))
    return cp.asnumpy(state.spin.vector), lengths


def test_same_sib_precession_nominal_scaling_radial_and_timestep_refinement():
    model = AnalyticSOC(radial=0.)
    spins, lengths = integrate(model)
    # F_m is the same for distinct nominal moments; no duplicate division by mu.
    angle = Constants.gamma / Constants.mu_B * float(model.field[2]) * .004
    exact = np.asarray([np.cos(angle), np.sin(angle), 0.])
    np.testing.assert_allclose(spins[:2], np.tile(exact, (2, 1)), atol=2e-8)
    assert np.any(cp.asnumpy(lengths[1]) < 1 - 1e-9)
    fine, _ = integrate(model, dt=.0005, steps=8)
    assert np.max(np.abs(fine[:2] - exact)) < np.max(np.abs(spins[:2] - exact)) / 3
    radial = AnalyticSOC()
    radial.field.zero_()
    stationary, _ = integrate(radial)
    np.testing.assert_allclose(stationary[:2], [[1., 0., 0.], [1., 0., 0.]], atol=1e-15)
    damped, _ = integrate(model, alpha=.1)
    assert np.all(damped[:2, 2] > 0.)  # energy decreases toward field
