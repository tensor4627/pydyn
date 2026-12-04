"""Public optional adapters select an exact layout without changing Python routes."""
import sys
from types import SimpleNamespace

import cupy as cp
import pytest

from pydyn.dynamics import Simulation, SimulationHook, _execution_adapters as adapters
from pydyn.dynamics import _resident_execution
from pydyn.dynamics._execution import signature, trusted_evaluator, trusted_hook
from pydyn.dynamics._resident_execution import ResidentExecution, native_support
from pydyn.dynamics.compiler.npt import lower_program
from pydyn.dynamics.ensembles.base import Ensemble, MomentumOp, PositionOp
from pydyn.dynamics.resident_api import RESIDENT_API_VERSION, ResidentBinding, register_resident_provider
from pydyn.forces import ForceEvaluator, ForceRegistry, LinearCombinationForceModel
from tests.test_force_cache import CountingForceModel
from tests.test_native_chains import native
from tests.test_prepared_execution import make


class ExtensionHook(SimulationHook):
    def __init__(self):
        self.enabled = True
        self.events = []

    def before_step(self, sim):
        self.events.append(('before', sim.step_count))

    def geometry_changed(self, state, context, fields):
        self.events.append(('geometry', fields))

    def after_step(self, sim):
        self.events.append(('after', sim.step_count))


class ExtensionBias(CountingForceModel):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.hook = ExtensionHook()


class ExtensionBinding(ResidentBinding):
    def __init__(self, evaluator, provider):
        super().__init__(ForceEvaluator.from_model(provider.components['physical']))
        self.hooks = [provider.components['bias'].hook]


def configured(owner):
    def matches(provider):
        bias = provider.components.get('bias')
        return type(bias) is ExtensionBias and bias.owner == owner and all(
            weight == 1. for weight in provider.weights.values())
    return matches


def composition(owner, *, cls=LinearCombinationForceModel, weight=1.):
    return cls({'physical': CountingForceModel(), 'bias': ExtensionBias(owner)},
               {'physical': 1., 'bias': weight})


def configuration(provider):
    bias = provider.components['bias']
    return id(bias), bias.stiffness, tuple(provider.weights.items())


def hook_supported(hook):
    return hook.enabled


@pytest.fixture
def register(monkeypatch):
    monkeypatch.setattr(adapters, '_public_providers', {})

    def adapter(matches, *, binding=ExtensionBinding):
        register_resident_provider(
            LinearCombinationForceModel, matches=matches, binding=binding,
            key=configuration, hook_type=ExtensionHook, trusted_hook=hook_supported)
    return adapter


def test_exact_configured_instances_and_immutable_registrations(register):
    assert RESIDENT_API_VERSION == 1

    class OtherBinding(ExtensionBinding):
        pass

    class DerivedComposition(LinearCombinationForceModel):
        pass

    selected = configured('extension')
    register(selected)
    register(selected)
    register(configured('other'), binding=OtherBinding)
    with pytest.raises(ValueError, match='immutable'):
        register(selected, binding=OtherBinding)

    for provider, expected in (
        (composition('extension'), ExtensionBinding),
        (composition('other'), OtherBinding),
        (composition('extension', weight=.5), ResidentBinding),
        (composition('extension', cls=DerivedComposition), ResidentBinding),
    ):
        evaluator = ForceEvaluator.from_model(provider)
        binding, public = adapters.resident_binding(evaluator)
        assert type(binding) is expected
        assert (public is not None) == (expected is not ResidentBinding)
        assert trusted_evaluator(evaluator, resident=True) == (expected is not ResidentBinding)
        assert not trusted_evaluator(evaluator)

    provider = composition('extension')
    evaluator = ForceEvaluator.from_model(provider)
    evaluator.registry.register('forces', CountingForceModel())
    assert type(adapters.resident_binding(evaluator)[0]) is ResidentBinding
    assert not trusted_evaluator(evaluator, resident=True)

    register(configured('extension'), binding=OtherBinding)
    ambiguous = ForceEvaluator.from_model(composition('extension'))
    assert type(adapters.resident_binding(ambiguous)[0]) is ResidentBinding
    assert not trusted_evaluator(ambiguous, resident=True)


def test_public_and_embedded_registrations_share_the_container_type(monkeypatch, register):
    class EmbeddedBinding(ExtensionBinding):
        pass

    monkeypatch.setattr(adapters, '_providers', {})
    adapters.register_provider(LinearCombinationForceModel, trusted=configured('embedded'),
        binding=EmbeddedBinding, key=lambda p: 'embedded' if p.components['bias'].owner == 'embedded' else None)
    register(lambda provider: True)

    embedded = ForceEvaluator.from_model(composition('embedded'))
    rejected = ForceEvaluator.from_model(composition('embedded', weight=.5))
    external = ForceEvaluator.from_model(composition('external'))
    assert type(adapters.resident_binding(embedded)[0]) is EmbeddedBinding
    assert type(adapters.resident_binding(rejected)[0]) is ResidentBinding
    assert type(adapters.resident_binding(external)[0]) is ExtensionBinding
    assert adapters.has_legacy_optional_integration(embedded)
    assert adapters.has_legacy_optional_integration(rejected)
    assert not adapters.has_legacy_optional_integration(external)


def test_public_adapter_requires_original_registry_dispatch(register, monkeypatch):
    register(configured('extension'))
    provider = composition('extension')
    ordinary = ForceEvaluator.from_model(provider)
    assert trusted_evaluator(ordinary, resident=True)

    class CustomRegistry(ForceRegistry):
        pass

    custom = ForceEvaluator(CustomRegistry(default_model=provider))
    assert not trusted_evaluator(custom, resident=True)
    monkeypatch.setattr(ordinary.registry, 'model_for', lambda prop: provider)
    assert not trusted_evaluator(ordinary, resident=True)
    assert type(adapters.resident_binding(ordinary)[0]) is ResidentBinding


def test_public_adapter_checks_builtin_composition_before_selecting(register, monkeypatch):
    register(configured('extension'))
    provider = composition('extension')
    evaluator = ForceEvaluator.from_model(provider)
    assert trusted_evaluator(evaluator, resident=True)
    monkeypatch.setattr(provider, 'invalidate_results', lambda: None)
    assert not trusted_evaluator(evaluator, resident=True)


def test_prepared_signature_freezes_only_matching_routes(register):
    def instance(owner):
        provider = composition(owner)
        ensemble = Ensemble()
        ensemble.op_list = [(MomentumOp(ForceEvaluator.from_model(provider)), 1.)]
        context = SimpleNamespace(resolve=lambda: None, constraints=())
        sim = Simulation(SimpleNamespace(N=0), context, .01, [], ensemble)
        return sim, provider

    unrelated, _ = instance('other')
    affected, provider = instance('extension')
    unrelated_signature, original = signature(unrelated), signature(affected)
    register(configured('extension'))
    assert signature(unrelated) == unrelated_signature
    frozen = signature(affected)
    assert frozen != original
    provider.components['bias'].stiffness = 2.
    assert signature(affected) != frozen
    provider.set_weights({'physical': 1., 'bias': .5})
    assert signature(affected) == original


def test_hook_trust_is_specific_to_resident_lowering(register):
    class DerivedHook(ExtensionHook):
        pass

    register(configured('extension'))
    provider = composition('extension')
    evaluator = ForceEvaluator.from_model(provider)
    hook = provider.components['bias'].hook
    ops = [(MomentumOp(evaluator), .5), (PositionOp(), 1.), (MomentumOp(evaluator), .5)]
    sim = make(ops, hooks=[hook])
    sim.initialize()
    assert not trusted_hook(hook)
    program, reason = lower_program(sim)
    assert program is not None and reason is None
    hook.enabled = False
    assert lower_program(sim)[0] is None
    sim.hooks = [DerivedHook()]
    assert lower_program(sim)[0] is None


def test_native_support_compares_the_exact_hook_objects(register, monkeypatch):
    from pydyn.forces import NEPForceModel

    class SpecialBinding(ExtensionBinding):
        def __init__(self, evaluator, provider):
            super().__init__(evaluator, provider)
            self.base = ForceEvaluator.from_model(NEPForceModel.__new__(NEPForceModel))

    # Equal-valued hooks both pass the registration guard but have separate history.
    monkeypatch.setattr(ExtensionHook, '__eq__', lambda self, other: type(other) is ExtensionHook)
    register(configured('extension'), binding=SpecialBinding)
    provider = composition('extension')
    evaluator = ForceEvaluator.from_model(provider)
    sim = make([(MomentumOp(evaluator), 1.)], hooks=[ExtensionHook()])
    sim.initialize()
    program, reason = lower_program(sim)
    assert program is not None and reason is None
    assert 'Custom hooks' in native_support(sim, program)


def test_native_support_keeps_modified_nep_batch_semantics_on_python_path(register):
    from pydyn.forces import NEPForceModel

    physical = NEPForceModel.__new__(NEPForceModel)
    physical.begin_batch = lambda: None

    class SpecialBinding(ExtensionBinding):
        def __init__(self, evaluator, provider):
            super().__init__(evaluator, provider)
            self.base = ForceEvaluator.from_model(physical)

    register(configured('extension'), binding=SpecialBinding)
    provider = composition('extension')
    evaluator = ForceEvaluator.from_model(provider)
    sim = make([(MomentumOp(evaluator), 1.)], hooks=[provider.components['bias'].hook])
    sim.initialize()
    program, reason = lower_program(sim)
    assert program is not None and reason is None
    assert 'Overridden NEP methods' in native_support(sim, program)


def test_resident_signature_survives_lazy_checked_neighbor_query():
    from pydyn.forces import NEPForceModel
    from pydyn.neighbors import SharedNeighborList

    service = SharedNeighborList({'physical': 3.})
    physical = NEPForceModel.__new__(NEPForceModel)
    physical.model_file, physical._lib, physical.symbols = 'example.txt', object(), ('H',)
    physical.neighbor_backend, physical._candidates = 'pydyn', object()
    physical.neighbor_list = service.view('physical')
    sim = make()
    sim.state.r[1, 0] = 1.
    execution = SimpleNamespace(physical=physical, service=service, sim=sim,
                                binding=ResidentBinding(None), barostat=None)

    assert service._master is None
    prepared = ResidentExecution.key(execution)
    physical.neighbor_list.find_neighbor(sim.state)
    assert service._master is not None
    assert ResidentExecution.key(execution) == prepared
    service._master.every = 2
    assert ResidentExecution.key(execution) != prepared


@pytest.mark.parametrize('owner', ['extension', 'other'])
def test_rejected_public_provider_preserves_full_hybrid_lifecycle(register, native, owner):
    register(configured('extension'))

    def trajectory():
        provider = composition(owner)
        evaluator = ForceEvaluator.from_model(provider)
        bias = provider.components['bias']
        ops = [(MomentumOp(evaluator), .5), (PositionOp(), 1.), (MomentumOp(evaluator), .5)]
        sim = make(ops, hooks=[bias.hook], observers=[
            lambda sim: bias.hook.events.append(('observe', sim.step_count))])
        sim.dt = 1e-4
        sim.state.r[:] = .2
        return sim, bias

    reference, reference_bias = trajectory()
    sim, bias = trajectory()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid', report
    reference.run(3)
    sim.run(3)
    cp.testing.assert_allclose(sim.state.r, reference.state.r, rtol=0, atol=1e-10)
    cp.testing.assert_allclose(sim.state.p, reference.state.p, rtol=0, atol=1e-10)
    assert bias.calls == reference_bias.calls
    assert bias.hook.events == reference_bias.hook.events
    assert bias.hook.events[:4] == [('before', 0), ('geometry', frozenset({'r'})),
                                    ('after', 1), ('observe', 1)]


@pytest.mark.parametrize('public_binding', [False, True])
def test_public_results_are_published_after_invalidation(public_binding):
    results = {'stale': object()}
    execution = SimpleNamespace(public_adapter=object() if public_binding else None,
        sim=SimpleNamespace(invalidate_caches=results.clear),
        binding=SimpleNamespace(publish=lambda _: results.update(current=True)))
    ResidentExecution._publish(execution)
    assert results == ({'current': True} if public_binding else {})


@pytest.mark.parametrize('foreign_stream', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_public_values_fence_the_native_snapshot_copy(monkeypatch, foreign_stream, failure):
    events = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, source):
            events.append(('wait', self.name, source.name))

    producer = Stream('native')
    consumer = Stream('caller') if foreign_stream else producer
    cuda = SimpleNamespace(default_stream=lambda device: producer,
                           current_stream=lambda device: consumer)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    snapshot = {'forces': object()}

    def copy_values():
        events.append(('copy', consumer.name))
        if failure:
            raise RuntimeError('copy failed')
        return snapshot

    execution = ResidentExecution.__new__(ResidentExecution)
    execution.sim = SimpleNamespace(state=SimpleNamespace(r=SimpleNamespace(device=SimpleNamespace(id=0))))
    execution.program = SimpleNamespace(values=copy_values)
    if failure:
        with pytest.raises(RuntimeError, match='copy failed'):
            execution.committed_values()
    else:
        assert execution.committed_values() is snapshot
    assert events == ([('wait', 'caller', 'native'), ('copy', 'caller'), ('wait', 'native', 'caller')]
                      if foreign_stream else [('copy', 'native')])


@pytest.mark.parametrize('failure', [False, True])
def test_public_refresh_owns_stream_order_accounting_and_publication(monkeypatch, failure):
    events = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def record(self):
            events.append(('record', self.name))
            return self.name

        def wait_event(self, event):
            events.append(('wait', self.name, event))

    cupy = SimpleNamespace(cuda=SimpleNamespace(
        get_current_stream=lambda: Stream('caller'), Stream=SimpleNamespace(null=Stream('native'))))
    monkeypatch.setattr(_resident_execution, 'cp', cupy)

    def refresh(step, time):
        events.append(('refresh', step, time))
        if failure:
            raise RuntimeError('refresh failed')

    execution = ResidentExecution.__new__(ResidentExecution)
    execution.public_adapter = object()
    execution.sim = SimpleNamespace(step_count=4, time=.2, _failed=False,
        invalidate_caches=lambda: events.append(('invalidate',)),
        _hook_error=lambda error: events.append(('error', str(error))))
    execution.plan = SimpleNamespace(validate=lambda: events.append(('validate',)))
    execution.program = SimpleNamespace(committed_step=4, force_calls=6, refresh=refresh)
    execution.binding = SimpleNamespace(record_calls=lambda delta: events.append(('calls', delta)),
        publish=lambda boundary: events.append(('publish', boundary.committed_step)))
    execution.physical = SimpleNamespace(evaluation_count=11)
    execution.last_calls = 5

    if failure:
        with pytest.raises(RuntimeError, match='refresh failed'):
            execution.refresh_at_current_step()
    else:
        execution.refresh_at_current_step()

    assert execution.sim._failed is failure
    assert (execution.sim.step_count, execution.sim.time) == (4, .2)
    assert (execution.physical.evaluation_count, execution.last_calls) == (12, 6)
    assert events[:7] == [('validate',), ('record', 'caller'), ('wait', 'native', 'caller'),
                          ('refresh', 4, .2), ('record', 'native'), ('wait', 'caller', 'native'),
                          ('calls', 1)]
    assert events[7:] == ([('error', 'refresh failed')] if failure else [('invalidate',), ('publish', 4)])
