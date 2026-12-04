"""Explicit force ownership and initialization follow actual operator routes."""
from types import SimpleNamespace

import pytest
from pydyn.forces import ForceEvaluator, ForceRegistry
from pydyn.forces.ownership import component_evaluators
from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp, Operator
from pydyn.forces.properties import FORCES, VIRIAL
from tests.test_prepared_execution import make
from tests.test_force_cache import CountingForceModel


class RecordingEvaluator(ForceEvaluator):
    def __init__(self):
        super().__init__(ForceRegistry())
        self.invalidations = []

    def invalidate(self, fields=None, **kwargs):
        self.invalidations.append((fields, kwargs))


def test_declared_hook_and_updater_routes_are_identity_deduplicated():
    first, second = RecordingEvaluator(), RecordingEvaluator()
    class Owner:
        def force_evaluators(self):
            return (first, first, second)
    sim = make([(PositionOp(), 1.0)])
    sim.hooks = [Owner()]
    sim.updaters = [Owner()]
    assert sim.force_evaluators() == (first, second)
    sim.invalidate_caches({'r'})
    for evaluator in (first, second):
        assert len(evaluator.invalidations) == 1
        fields, values = evaluator.invalidations[0]
        assert fields == frozenset({'r'}) and values['state'] is sim.state


@pytest.mark.parametrize('declaration', [None, 3, 'none', (None,), (object(),)])
def test_unknown_or_invalid_ownership_is_not_empty(declaration):
    class Owner:
        def force_evaluators(self):
            return declaration
    with pytest.raises(TypeError, match='force_evaluators'):
        component_evaluators(Owner())
    assert component_evaluators(SimpleNamespace(force_evaluators=lambda: ())) == ()


def test_initialization_validates_each_route_instead_of_ensemble_union():
    forces = CountingForceModel()
    forces.implemented_properties = [FORCES]
    virial = CountingForceModel()
    virial.implemented_properties = [VIRIAL]
    force_eval, virial_eval = (ForceEvaluator.from_model(model) for model in (forces, virial))
    class VirialRead(Operator):
        required_properties = (VIRIAL,)
        force_evaluator = virial_eval
        def apply(self, state, context, dt):
            pass
    sim = make([(MomentumOp(force_eval), 0.5), (PositionOp(), 1.0), (VirialRead(), 1.0)])
    sim.ensemble.force_evaluator = force_eval
    sim.initialize()
    assert sim._initialized
    virial.implemented_properties = []
    invalid = make([(VirialRead(), 1.0)])
    with pytest.raises(ValueError, match='cannot provide'):
        invalid.initialize()


def test_prepared_callback_cannot_replace_declared_route():
    first, second = RecordingEvaluator(), RecordingEvaluator()
    class Hook:
        evaluator = first
        def force_evaluators(self):
            return (self.evaluator,)
        def before_step(self, sim):
            self.evaluator = second
    sim = make([(PositionOp(), 1.0)])
    sim.hooks = [Hook()]
    sim.prepare()
    with pytest.raises(RuntimeError):
        sim.run(1)
    assert sim.step_count == 0


def test_monte_carlo_updater_declares_energy_evaluator():
    from pydyn.mc.updater import MonteCarloUpdater
    evaluator = RecordingEvaluator()
    updater = MonteCarloUpdater(SimpleNamespace(energy=SimpleNamespace(force_evaluator=evaluator)), 1, 1)
    assert updater.force_evaluators() == (evaluator,)


def test_optional_hook_defaults_are_stateless_and_keep_ordinary_md():
    from pydyn.dynamics import SimulationHook
    hook = SimulationHook()
    assert hook.force_evaluators() == ()
    sim = make([(PositionOp(), 1.0)])
    sim.hooks = [hook]
    sim.run(2)
    assert sim.step_count == 2
