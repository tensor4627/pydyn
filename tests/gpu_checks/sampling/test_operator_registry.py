"""Registration and local Python boundaries with real CUDA execution."""
import cupy as cp
import pytest
from pydyn.dynamics.ensembles.base import Operator
from pydyn.dynamics.compiler import register_pointwise, PointwiseProgram, Store, field
from pydyn.dynamics.compiler.planner import lower
from .test_native_atomic_plan import ordinary
from .test_resident_execution import factory


def registered():
    class Scale(Operator):
        planning_mode = 'read_then_write'
        modifies = ('p',)
        def apply(self, state, context, dt):
            state.p *= .99
    program = PointwiseProgram((Store('p',field('p')*.99),))
    register_pointwise(Scale,program)
    return Scale,program


def test_registration_contract():
    cls,program = registered()
    assert lower(cls())[0] == program
    class Child(cls):
        pass
    assert lower(Child())[0] is None
    cls.apply = lambda *args:None
    assert lower(cls())[0] is None
    with pytest.raises(ValueError,match='effects'):
        register_pointwise(cls,PointwiseProgram((Store('r',field('r')),)))


def test_registered_resident_and_registration_invalidation(factory):
    cls,program = registered()
    sims = [ordinary(factory(),'nve',False)[0] for _ in range(2)]
    for sim in sims:
        sim.ensemble.op_list.insert(1,(cls(),1.))
    report = sims[1].prepare(backend='device')
    assert report['execution_type']=='resident',report
    sims[0].run(3); sims[1].run(3)
    cp.testing.assert_allclose(sims[0].state.p,sims[1].state.p,rtol=0,atol=1e-10)
    register_pointwise(cls,program)
    with pytest.raises(RuntimeError,match='prepare'):
        sims[1].run(1)


@pytest.mark.parametrize('replace',[False,True])
def test_local_opaque_between_native_nodes(factory,replace):
    events=[]
    class Custom(Operator):
        modifies = None
        def apply(self,state,context,dt):
            events.append(dt)
            if replace: state.p=state.p.copy()*.99
            else: state.p *= .99
    sims = [ordinary(factory(),'nve',False)[0] for _ in range(2)]
    for sim in sims: sim.ensemble.op_list.insert(1,(Custom(),.25))
    report=sims[1].prepare(backend='device')
    assert report['execution_type']=='hybrid',report
    executor=sims[1]._execution_plan.hybrid_execution
    assert [r['kind'] for r in executor.operator_report].count('python_operator')==1
    assert sum(r['graph_submissions'] for r in executor.operator_report)==3
    sims[0].run(3);sims[1].run(3)
    assert len(events)==6
    assert events==[sims[0].dt*.25]*6
    for name in ('r','p','box'):
        cp.testing.assert_allclose(getattr(sims[0].state,name),getattr(sims[1].state,name),rtol=0,atol=1e-10)
    assert sum(v for k,v in executor.counts.items() if k.startswith('opaque operator'))==3


def test_opaque_failure_does_not_resume(factory):
    class Broken(Operator):
        modifies=('p',)
        def apply(self,state,context,dt):
            state.p *= .5
            raise ValueError('stop here')
    sim=ordinary(factory(),'nve',False)[0]
    sim.ensemble.op_list.insert(1,(Broken(),1.))
    sim.prepare(backend='device')
    with pytest.raises(ValueError,match='stop here'):sim.run(1)
    snapshot=sim.state.p.copy()
    with pytest.raises(RuntimeError):sim.run(1)
    cp.testing.assert_array_equal(snapshot,sim.state.p)
    assert sim.step_count==0
    sim.prepare(False)
    with pytest.raises(RuntimeError):sim.run(1)


def test_readable_report_and_geometry_boundary(factory):
    from pydyn.dynamics.compiler import format_execution_plan
    calls=[]
    class Move(Operator):
        modifies=None
        def apply(self,state,context,dt):
            state.r[0,0] += .001
    class Hook:
        def geometry_changed(self,state,context,changed):
            calls.append(changed)
    sim=ordinary(factory(),'nve',False)[0]
    sim.hooks=[Hook()]
    sim.ensemble.op_list.insert(1,(Move(),1.))
    report=sim.prepare(backend='device')
    assert 'python_operator' in format_execution_plan(report)
    assert 'graph_submissions' in format_execution_plan(report)
    sim.run(1)
    assert calls==[frozenset({'r','box'}),frozenset({'r'})]
    executor=sim._execution_plan.hybrid_execution
    assert not executor.planned[1].requests
