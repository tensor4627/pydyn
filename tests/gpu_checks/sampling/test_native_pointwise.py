"""Declared pointwise programs run inside NPT without a Python step boundary."""
import cupy as cp
import pytest
from .test_resident_execution import factory, compare
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp
from pydyn.sampling import save_checkpoint, load_checkpoint


def operator(kind='momentum'):
    if kind == 'position':
        stores = (Store('r', field('r') + .02*timestep()*field('p')/field('m')),)
    elif kind == 'ordered':
        stores = (Store('p', field('p')*exp(-.1*timestep())),
                  Store('r', field('r') + .02*timestep()*field('p')/field('m')))
    else:
        stores = (Store('p', field('p')*exp(-.1*timestep())),)
    return PointwiseOp(PointwiseProgram(stores), label=kind)


def insert(sim, kind='momentum', scales=(.3,)):
    sim.ensemble.op_list[4:4] = [(operator(kind), scale) for scale in scales]


@pytest.mark.parametrize('kind,scales', [('momentum',(.3,)), ('position',(.7,)),
    ('ordered',(.2,.8)), ('momentum',(0.,-.2,.6))])
def test_pointwise_native_composition(factory, kind, scales):
    reference, native = factory(), factory()
    for sim,_,_ in (reference,native): insert(sim,kind,scales);sim.initialize()
    sim,bias,_=native
    before=sim.state.copy();revision=bias.runtime.revision
    report=sim.prepare(backend='device')
    assert report['execution_type']=='resident',report
    for name in ('r','p','box'):cp.testing.assert_array_equal(getattr(sim.state,name),getattr(before,name))
    assert bias.runtime.revision==revision
    nodes=[n for n in report['operator_compilation'] if n['kind']=='pointwise']
    assert len(nodes)==len(scales)
    assert all(n['kernel_hash'] and n['cuda_source'] for n in nodes)
    def forbidden(*args,**kwargs):raise AssertionError('Entered Python during native execution')
    sim.step=forbidden
    for segment in sim._execution_plan.resident_execution.pointwise_segments.values():
        segment.region.launch=forbidden
    reference[0].run(4);sim.run(2);sim.run(2)
    compare(reference,native)
    assert sim._execution_plan.resident_execution.program.instruction_dispatches==4*len(report['operator_compilation'])


def test_pointwise_restart_rebind_and_nondefault_stream(factory,tmp_path):
    a,b=factory(ramp=True),factory(ramp=True)
    for sim,_,_ in (a,b):insert(sim,'ordered')
    b[0].prepare(backend='device');a[0].run(2);b[0].run(2)
    path=save_checkpoint(b[0],b[1],tmp_path/'pointwise.json',physical_id='pointwise')
    c=factory(ramp=True);insert(c[0],'ordered')
    load_checkpoint(c[0],c[1],path,physical_id='pointwise')
    assert c[0]._execution_plan is None
    c[0].prepare(backend='device')
    ready=cp.cuda.get_current_stream().record()
    with cp.cuda.Stream(non_blocking=True) as stream:
        stream.wait_event(ready)
        c[0].state.p=c[0].state.p.copy()
        c[0].run(2)
        stream.synchronize()
    a[0].run(2);b[0].run(2);compare(a,b);compare(a,c)
    c[0].prepare(False)
    assert c[0]._execution_plan is None


def test_pointwise_program_mutation_requires_reprepare(factory):
    sim,_,_=factory();insert(sim);sim.prepare(backend='device')
    sim.ensemble.op_list[4][0].program=operator('position').program
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0
    sim.prepare(backend='device');sim.run(1)


def test_pointwise_metadata_override_falls_back(factory,monkeypatch):
    sim,_,_=factory();insert(sim)
    monkeypatch.setattr(PointwiseOp,'planning_mode','opaque')
    report=sim.prepare(backend='device')
    assert report['execution_type']!='resident'
    assert any('metadata' in why for why in report['fallbacks'])


def test_pointwise_property_override_invalidates_plan(factory,monkeypatch):
    sim,_,_=factory();insert(sim);sim.prepare(backend='device')
    monkeypatch.setattr(PointwiseOp,'modifies',property(lambda self:self.program.writes))
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0


def test_final_geometry_change_retains_original_commit_semantics(factory):
    sim,_,_=factory();sim.ensemble.op_list.append((operator('position'),1.))
    report=sim.prepare(backend='device')
    assert report['execution_type']!='resident'
    assert any('Final geometry' in why for why in report['fallbacks'])
