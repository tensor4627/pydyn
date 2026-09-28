"""Engine-neutral lifecycle tests; do not require pyGAS."""
from types import SimpleNamespace

import pytest

from pydyn.dynamics.ensembles.base import Ensemble, Operator
from pydyn.dynamics import Simulation


class Move(Operator):
    modifies = ("r",)

    def apply(self, state, context, dt):
        state.r += dt


class Hook:
    def __init__(self):
        self.events = []

    def on_initialize(self, sim):
        self.events.append(("init", sim.step_count))

    def before_step(self, sim):
        self.events.append(("begin", sim.step_count))

    def geometry_changed(self, state, context, fields):
        self.events.append(("geometry", fields))

    def after_step(self, sim):
        self.events.append(("end", sim.step_count))

    def on_error(self, sim, error):
        self.events.append(("error", type(error).__name__))


def simulation(hooks=(), operator=None):
    conditions = SimpleNamespace(constraints=[])
    context = SimpleNamespace(resolve=lambda **kwargs: conditions)
    ensemble = Ensemble()
    ensemble.op_list = [(operator or Move(), 1.0)]
    return Simulation(SimpleNamespace(r=0.0), context, 0.5, [], ensemble, hooks=list(hooks))


def test_order_and_legacy_no_hook_path():
    hook = Hook()
    sim = simulation([hook])
    sim.run(2)
    assert hook.events == [("init", 0), ("begin", 0), ("geometry", frozenset({"r"})), ("end", 1),
                           ("begin", 1), ("geometry", frozenset({"r"})), ("end", 2)]
    legacy = simulation()
    legacy.run(2)
    assert legacy.state.r == sim.state.r == 1.0


def test_failure_does_not_commit_and_cannot_continue():
    class Broken(Move):
        def apply(self, state, context, dt):
            raise ValueError("broken operator")
    hook = Hook()
    sim = simulation([hook], Broken())
    with pytest.raises(ValueError, match="broken operator"):
        sim.step()
    assert sim.step_count == 0
    assert hook.events[-1] == ("error", "ValueError")
    with pytest.raises(RuntimeError, match="[Ff]ailed"):
        sim.step()


def test_duplicate_hook_rejected():
    hook = Hook()
    with pytest.raises(ValueError, match="twice"):
        simulation([hook, hook])


def test_initialization_failure_notifies_error_once():
    class BrokenHook(Hook):
        def on_initialize(self, sim):
            raise ValueError("initialization failed")
    hook = BrokenHook()
    sim = simulation([hook])
    with pytest.raises(ValueError, match="initialization failed"):
        sim.step()
    assert hook.events == [("error", "ValueError")]
    assert sim._failed


def test_finalization_hook_runs_after_observer_failure():
    events = []
    class Cleanup:
        def on_finalize(self, sim):
            events.append("cleanup")
    class Observer:
        def finalize(self):
            raise ValueError("observer failed")
    sim = simulation([Cleanup()])
    sim.observers = [Observer()]
    with pytest.raises(ValueError, match="observer failed"):
        sim.finalize()
    assert events == ["cleanup"]


def test_three_argument_custom_ensemble_still_runs_without_hooks():
    class Legacy:
        op_list = []

        def step(self, state, context, dt):
            state.r += dt
    sim = simulation()
    sim.ensemble = Legacy()
    sim.run(2)
    assert sim.state.r == 1.0
    sim = simulation([Hook()])
    sim.ensemble = Legacy()
    with pytest.raises(TypeError, match="does not support"):
        sim.initialize()
