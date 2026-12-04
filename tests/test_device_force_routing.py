"""Device execution follows operator routes without an ensemble force owner."""
import cupy as cp
import pytest

from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp, Operator
from pydyn.dynamics.compiler.npt import lower_program
from pydyn.dynamics._resident_execution import native_support
from pydyn.forces import ForceEvaluator, ForceRegistry
from tests.test_force_cache import CountingForceModel
from tests.test_prepared_execution import make
from tests.test_native_chains import native


def routed_simulation(count):
    models = [CountingForceModel() for _ in range(count)]
    for index, model in enumerate(models):
        model.stiffness = 1.0 + 6.0 * index
    evaluators = [ForceEvaluator.from_model(model) for model in models]
    sim = make([(MomentumOp(evaluators[0]), 0.5), (PositionOp(), 1.0),
                (MomentumOp(evaluators[-1]), 0.5)])
    sim.dt = 1e-4
    sim.state.r[:] = 0.2
    return sim, models, evaluators


def test_force_free_resident_has_explicit_reason():
    sim = make()
    sim.initialize()
    instructions, reason = lower_program(sim)
    assert instructions is None and 'no operator force evaluator' in reason
    assert 'no operator force evaluator' in native_support(sim)
    report = sim.prepare(backend='device')
    assert any('no operator force evaluator' in entry for entry in report['fallbacks'])
    sim.run(1)
    cp.testing.assert_allclose(sim.state.r, 0.01)


@pytest.mark.parametrize('count', [1, 2])
def test_operator_owned_routes_match_ordinary_execution(native, count):
    reference, _, _ = routed_simulation(count)
    sim, models, _ = routed_simulation(count)
    assert not hasattr(sim.ensemble, 'force_evaluator')
    sim.initialize()
    instructions, reason = lower_program(sim)
    assert instructions is None
    resident_reason = native_support(sim)
    if count == 2:
        assert 'different force routing' in reason and 'multiple evaluators' in reason
        assert 'different force routing' in resident_reason
    else:
        assert 'different force routing' not in reason
    before = sim.state.r.copy()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid', report
    if count == 2:
        assert any('different force routing' in entry for entry in report['fallbacks'])
    cp.testing.assert_array_equal(sim.state.r, before)
    reference.run(3)
    sim.run(3)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(sim.state, name), getattr(reference.state, name),
                                   rtol=0, atol=1e-10)
    assert all(model.calls for model in models)


@pytest.mark.parametrize('adapter_index', [0, 1])
def test_hybrid_checks_each_operator_adapter(monkeypatch, adapter_index):
    from pydyn.dynamics import _execution_adapters as adapters
    from pydyn.dynamics._hybrid_execution import supported
    monkeypatch.setattr(adapters, '_evaluators', {})
    monkeypatch.setattr(adapters, '_hooks', {})
    class OptionalEvaluator(ForceEvaluator):
        pass
    class Hook:
        pass
    adapters.register(OptionalEvaluator, trusted=lambda e: False,
                      binding=adapters.PhysicalBinding, hook_type=Hook,
                      trusted_hook=lambda h: False)
    sim, _, evaluators = routed_simulation(2)
    optional = OptionalEvaluator(evaluators[adapter_index].registry)
    sim.ensemble.op_list[adapter_index * 2][0].force_evaluator = optional
    sim.initialize()
    reason = supported(sim)
    assert reason is not None and 'Optional force integrations' in reason
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'fallback'
    assert any('Optional force integrations' in entry for entry in report['fallbacks'])


def test_device_freezes_compatibility_evaluator_route(native):
    sim = make()
    sim.ensemble.force_evaluator = ForceEvaluator.from_model(CountingForceModel())
    sim.prepare(backend='device')
    sim.ensemble.force_evaluator = ForceEvaluator.from_model(CountingForceModel())
    with pytest.raises(RuntimeError, match='prepare'):
        sim.step()
    cp.testing.assert_array_equal(sim.state.r, 0)


def test_opaque_boundary_invalidates_all_unique_routes(native, monkeypatch):
    sim, _, evaluators = routed_simulation(2)
    compatibility = ForceEvaluator.from_model(CountingForceModel())
    sim.ensemble.force_evaluator = compatibility
    events = []
    for label, evaluator in zip(('a', 'b', 'compatibility'), [*evaluators, compatibility]):
        original = evaluator.invalidate
        def invalidate(*args, label=label, original=original, **kwargs):
            events.append(label)
            return original(*args, **kwargs)
        monkeypatch.setattr(evaluator, 'invalidate', invalidate)
    class Opaque(Operator):
        def apply(self, state, context, dt):
            events.append('opaque')
    # Repeated operator routes invalidate once; the legacy route is supplementary.
    sim.ensemble.op_list.insert(0, (MomentumOp(evaluators[0]), 0.0))
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid'
    events.clear()
    sim._execution_plan.hybrid_execution.apply_opaque(Opaque(), sim.dt)
    assert events[3] == 'opaque'
    assert set(events[:3]) == set(events[4:]) == {'a', 'b', 'compatibility'}
    assert len(events) == 7
