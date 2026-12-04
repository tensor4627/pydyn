"""The legacy physical registry remains live outside prepared execution."""
import cupy as cp

from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from .engine import make_sim
from .models import PairCV, fixture_config


class PositionHarmonic(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = frozenset({'r'})
    cache_context_fields = frozenset()

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            self.results = {POTENTIAL_ENERGY: .5 * cp.sum(state.r ** 2),
                            FORCES: -state.r.copy(), VIRIAL: -state.r.T @ state.r}


class MassHarmonic(PositionHarmonic):
    cache_state_fields = frozenset({'r', 'm'})

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            weighted = state.m[:, None] * state.r
            self.results = {POTENTIAL_ENERGY: .5 * cp.sum(state.r * weighted),
                            FORCES: -weighted, VIRIAL: -state.r.T @ weighted}


def test_legacy_registry_routing_changes_do_not_retain_stale_dependency_union():
    from pydyn.bias import BiasedForceEvaluator
    from pydyn.forces import ForceEvaluator
    sim, bias, _ = make_sim(PairCV(), fixture_config('cvonly'))
    old = sim.ensemble.force_evaluator
    base = ForceEvaluator.from_model(PositionHarmonic())
    evaluator = BiasedForceEvaluator(base, bias)
    sim.ensemble.force_evaluator = evaluator
    for op, _ in sim.ensemble.op_list:
        if getattr(op, 'force_evaluator', None) is old:
            op.force_evaluator = evaluator
    sim.initialize()
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    base.registry.default_model = MassHarmonic()
    first = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES].copy()
    sim.state.m *= 2
    second = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES]
    cp.testing.assert_array_equal(second, 2 * first)
    sim.state.m *= 2
    sim.invalidate_caches({'m'})
    third = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES]
    cp.testing.assert_array_equal(third, 4 * first)
    assert bias.runtime.model_calls == 1 and bias.runtime.last_step == 0


def test_legacy_composition_respects_custom_no_cache_policy():
    from pydyn.bias import BiasedForceEvaluator
    from pydyn.forces import ForceEvaluator
    class Uncached(PositionHarmonic):
        def cache_matches(self, state, context):
            return False

        def compute(self, state, context, properties=None):
            self.calls = getattr(self, 'calls', 0) + 1
            self.invalidate_results()
            super().compute(state, context, properties)

    sim, bias, _ = make_sim(PairCV(), fixture_config('cvonly'))
    physical = Uncached()
    evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
    old = sim.ensemble.force_evaluator
    sim.ensemble.force_evaluator = evaluator
    for op, _ in sim.ensemble.op_list:
        if getattr(op, 'force_evaluator', None) is old:
            op.force_evaluator = evaluator
    sim.initialize()
    before = getattr(physical, 'calls', 0)
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    assert physical.calls == before + 2
    assert bias.runtime.model_calls == 1
