"""Straight-line dispatch preserves scopes and callback barriers."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import pytest
from pydyn.dynamics import _execution
from pydyn.dynamics.ensembles.base import PositionOp
from tests.test_prepared_execution import make


def test_empty_requests_avoid_interpreter_contexts():
    sim=make();report=sim.prepare()
    assert 'Generated fixed operator call sequence' in report['optimized']
    with patch.object(_execution,'ExitStack',side_effect=AssertionError('interpreted')):
        with patch.object(_execution,'trusted_hook',side_effect=AssertionError('runtime decision')):
            sim.run(2)
    cp.testing.assert_allclose(sim.state.r,.02)


def test_known_hook_decisions_are_prebound():
    events=[]
    class Hook:
        def before_step(self,sim):events.append('before')
        def geometry_changed(self,*args):events.append('geometry')
        def after_step(self,sim):events.append('after')
    sim=make(hooks=[Hook()]);sim.prepare()
    with patch.object(_execution,'trusted_hook',side_effect=AssertionError('runtime decision')):
        sim.run(2)
    assert events==['before','geometry','after']*2


@pytest.mark.parametrize('failure',['none','body','second_enter'])
def test_request_lifetimes_and_exception_unwinding(failure):
    events=[]
    class Eval:
        def __init__(self,name):self.name=name
        @contextmanager
        def planned_requests(self,state,properties):
            events.append('enter'+self.name)
            if failure=='second_enter' and self.name=='b':raise RuntimeError('entry')
            try:yield
            finally:events.append('exit'+self.name)
    def apply(*args):
        events.append('apply')
        if failure=='body':raise RuntimeError('body')
    a,b=Eval('a'),Eval('b')
    node=(apply,1.,{a:{},b:{}},frozenset(),(),False)
    fn=_execution.compile_executor([node],lambda:events.append('validate'))
    if failure=='none':fn(None,SimpleNamespace(constraints=[]),.01)
    else:
        with pytest.raises(RuntimeError):fn(None,SimpleNamespace(constraints=[]),.01)
    assert events==({'none':['entera','enterb','apply','exitb','exita'],
                     'body':['entera','enterb','apply','exitb','exita'],
                     'second_enter':['entera','enterb','exita']}[failure])


def test_large_sequence_retains_interpreter():
    # Actual observation boundaries prevent the CUDA compiler from reducing
    # 129 operators to 17 kernels; exercise the dispatcher limit itself.
    class Hook:
        def geometry_changed(self, *args):
            pass
    sim=make([(PositionOp(),1.) for _ in range(129)], hooks=[Hook()]);report=sim.prepare()
    assert any('Large operator' in s for s in report['fallbacks'])
    sim.run(1);cp.testing.assert_allclose(sim.state.r,1.29)


def test_prebound_request_method_mutation_invalidates():
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.dynamics.ensembles.base import MomentumOp
    from tests.test_force_cache import CountingForceModel
    evaluator=ForceEvaluator.from_model(CountingForceModel())
    sim=make([(MomentumOp(evaluator),.5)]);sim.prepare()
    evaluator.planned_requests=lambda *args:None
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)


def test_fusion_static_choices_are_prepared():
    from pydyn import TargetStress
    from pydyn.dynamics import _npt_fusion
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from tests.test_npt_emt import make_copper_simulation
    config=BarostatConfig.iso(1.)
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys(config.components,0.)),barostat=config)
    sim.prepare()
    with patch.object(_npt_fusion,'supported',side_effect=AssertionError('static dispatch repeated')):
        with patch.object(_npt_fusion,'flow',side_effect=AssertionError('generic wrapper repeated')):
            sim.run(2)
    config.couple='none'
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)


def test_long_pointwise_sequence_compacts_before_dispatch_limit():
    sim = make([(PositionOp(), 1.) for _ in range(129)])
    report = sim.prepare()
    assert len(sim._execution_plan.nodes) == 17
    assert not any('Large operator' in s for s in report['fallbacks'])
    sim.run(1)
    cp.testing.assert_allclose(sim.state.r, 1.29)
