"""Prepared dispatch preserves runtime data and detects stale structure."""
from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import pytest
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles.base import Ensemble, Operator, PositionOp


def make(ops=None, **kw):
    state=State(r=cp.zeros((2,3)), p=cp.ones((2,3)), m=cp.ones(2),
                box=cp.eye(3)*20, atomic_number=cp.ones(2,dtype=cp.int32), pbc=cp.ones(3,dtype=bool))
    e=Ensemble();e.op_list=ops if ops is not None else [(PositionOp(),1.)]
    return Simulation(state,SimulationContext(),.01,[],e,**kw)


def test_prepare_no_step_and_reprepare():
    sim=make();sim.initialize();r=sim.state.r.copy();p=sim.state.p.copy()
    first=sim.prepare();second=sim.prepare()
    assert first['optimized']==second['optimized'] and sim.step_count==0 and sim.time==0
    cp.testing.assert_array_equal(sim.state.r,r);cp.testing.assert_array_equal(sim.state.p,p)
    with patch('pydyn.dynamics.ensembles.base.compile_force_plan',side_effect=AssertionError('replanned')):
        sim.run(3)
    cp.testing.assert_allclose(sim.state.r,.03)
    sim.prepare(False);assert sim._execution_plan is None
    sim.run(1);assert sim.step_count==4


@pytest.mark.parametrize('edit',['scale','apply','layout','dt','ops'])
def test_structural_edits_rejected_before_step(edit):
    sim=make();sim.prepare()
    if edit=='scale':sim.ensemble.op_list[0]=(sim.ensemble.op_list[0][0],.5)
    if edit=='apply':sim.ensemble.op_list[0][0].apply=lambda *a:None
    if edit=='layout':sim.state.r=sim.state.r.astype(cp.float32)
    if edit=='dt':sim.dt=.02
    if edit=='ops':sim.ensemble.op_list.append((PositionOp(),1.))
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0
    sim.prepare();sim.run(1)


def test_runtime_arrays_are_not_frozen():
    sim=make();sim.prepare();sim.state.p[:]=2;sim.state.r=cp.ones((2,3))
    sim.step();cp.testing.assert_allclose(sim.state.r,1.02)


def test_unknown_operator_is_barrier():
    class Change(Operator):
        def apply(self,state,context,dt):sim.ensemble.op_list.append((PositionOp(),1.))
    sim=make([(Change(),1.),(PositionOp(),1.)]);sim.prepare()
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    cp.testing.assert_array_equal(sim.state.r,0)


def test_hook_and_observer_order():
    events=[]
    class Hook:
        def before_step(self,sim):events.append('before')
        def geometry_changed(self,state,ctx,fields):events.append(tuple(sorted(fields)))
        def after_step(self,sim):events.append('commit')
    sim=make(hooks=[Hook()],observers=[lambda sim:events.append('observe')]);sim.prepare();sim.run(1)
    assert events==['before',('r',),'commit','observe']


def test_callback_structural_edit_blocks_following_work():
    class Hook:
        def before_step(self,sim):sim.dt=.1
    sim=make(hooks=[Hook()]);sim.prepare()
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim._failed and sim.step_count==0


def test_custom_ensemble_keeps_step_override():
    sim=make();calls=[]
    sim.ensemble.step=lambda *a,**kw:calls.append(1)
    report=sim.prepare();assert report['fallbacks']
    sim.run(2);assert calls==[1,1]


def test_run_checks_structure_once_without_callbacks():
    sim=make();sim.prepare();original=sim._execution_plan.validate;calls=[]
    def counted():calls.append(1);original()
    sim._execution_plan.validate=counted
    sim.run(3);assert len(calls)==1
    sim.step();assert len(calls)==2


def test_custom_context_mutation_is_barrier():
    sim=make();sim.prepare()
    original=sim.context.resolve
    def resolve(**kw):
        sim.ensemble.op_list.append((PositionOp(),1.))
        return original(**kw)
    sim.context.resolve=resolve
    sim.prepare()
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0


def test_constraint_change_is_structural():
    sim=make();sim.prepare()
    sim.context.constraints.append(SimpleNamespace(apply=lambda *a:None))
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)


def test_force_route_change_invalidates():
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.dynamics.ensembles.base import MomentumOp
    from tests.test_force_cache import CountingForceModel
    evaluator=ForceEvaluator.from_model(CountingForceModel())
    sim=make([(MomentumOp(evaluator),.5),(PositionOp(),1.)]);sim.prepare()
    evaluator.registry.default_model=CountingForceModel()
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0


def test_unknown_force_provider_mutation_is_barrier():
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.dynamics.ensembles.base import MomentumOp
    from tests.test_force_cache import CountingForceModel
    class Mutating(CountingForceModel):
        def compute(self,*args,**kw):
            result=super().compute(*args,**kw)
            sim.dt=.02
            return result
    sim=make([(MomentumOp(ForceEvaluator.from_model(Mutating())),.5),(PositionOp(),1.)]);sim.prepare()
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    cp.testing.assert_array_equal(sim.state.r,0)


@pytest.mark.parametrize('generated', [True, False])
def test_builtin_class_override_blocks_following_operator(monkeypatch, generated):
    from pydyn.dynamics import _execution
    if not generated:
        monkeypatch.setattr(_execution, 'compile_executor', lambda *args: None)
    calls = []
    class Following(Operator):
        def apply(self, state, context, dt):
            calls.append('following')
    def changed(self, state, context, dt):
        calls.append('override')
        sim.ensemble.op_list.append((PositionOp(), 1.0))
    monkeypatch.setattr(PositionOp, 'apply', changed)
    sim = make([(PositionOp(), 1.0), (Following(), 1.0)])
    sim.prepare()
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(1)
    assert calls == ['override']
    assert sim.step_count == 0
    cp.testing.assert_array_equal(sim.state.r, 0)
