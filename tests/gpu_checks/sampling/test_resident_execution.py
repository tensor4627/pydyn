"""True Torch/CuPy/native checks; private NEP artifacts are supplied externally."""
import os
import gc
import cupy as cp
import numpy as np
import pytest
import torch
from ase.build import bulk
from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import Simulation, MTTKNPT
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.sampling import SamplingConfig, PyGASForceModel, BiasedForceEvaluator, save_checkpoint, load_checkpoint
from pydyn.sampling.masked import MaskedMeanDistanceUmbrella


@pytest.fixture
def factory():
    model=os.getenv('PYDYN_PAIRS_MODEL');library=os.getenv('PYDYN_PAIRS_LIBRARY')
    if not model or not library:pytest.skip('Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY')
    pytest.importorskip('pydyn.dynamics._native_device')
    atoms=bulk('GaN','wurtzite',a=3.19,c=5.19)*(5,5,3)
    def make(*, ramp=False):
        state=State().from_atoms(atoms)
        state.p=cp.asarray(np.random.default_rng(123).normal(0,3.,(len(atoms),3)))
        physical=NEPForceModel(model,library=library,neighbor_backend='pydyn')
        cfg=SamplingConfig('static',tuple(map(int,atoms.numbers)),1,3.,64)
        bias=PyGASForceModel(MaskedMeanDistanceUmbrella(2.,.2),cfg,CudaNeighborList(len(atoms),64,3.))
        SharedNeighborList.bind({'nep':physical,'bias':bias},skin=.3)
        evaluator=BiasedForceEvaluator(ForceEvaluator.from_model(physical),bias)
        ensemble=MTTKNPT(.1,BarostatConfig.iso(1.),evaluator)
        from pydyn.schedules import LinearRamp
        context=SimulationContext(target_temp=LinearRamp(300.,310.,0.,.01) if ramp else 300.,constraints=[],
            target_stress=TargetStress(dict.fromkeys(('x','y','z'),LinearRamp(0.,.01,0.,.01) if ramp else 0.),unit='GPa'))
        sim=Simulation(state,context,.001,[],ensemble,hooks=[bias])
        return sim,bias,physical
    yield make
    gc.collect();cp.cuda.runtime.deviceSynchronize();cp.get_default_memory_pool().free_all_blocks();torch.cuda.empty_cache()


def compare(a,b):
    for name in ('r','p','box'):
        cp.testing.assert_allclose(getattr(a[0].state,name),getattr(b[0].state,name),rtol=0,atol=1e-10)
    for (_,x),(_,y) in zip(a[0].state.iter_extensions(),b[0].state.iter_extensions()):
        for k,v in vars(x).items():
            if isinstance(v,cp.ndarray):cp.testing.assert_allclose(v,getattr(y,k),rtol=0,atol=1e-10)
    for k in ('cv_now','bias','forces','virial'):
        torch.testing.assert_close(a[1].runtime.current[k],b[1].runtime.current[k],rtol=0,atol=1e-10)
    assert a[1].runtime.last_step==b[1].runtime.last_step==a[0].step_count==b[0].step_count


def test_resident_native_loop_and_segmented_calls(factory):
    a,b=factory(),factory()
    a[0].initialize();b[0].initialize()
    initial=b[0].state.copy();revision=b[1].runtime.revision
    report=b[0].prepare(backend='device')
    assert report['execution_type']=='resident',report
    assert 'Active-prefix umbrella CUDA graph' in report['captured']
    cp.testing.assert_array_equal(initial.p,b[0].state.p)
    assert b[1].runtime.revision==revision
    # A native run must not accidentally use the Python step loop.
    def forbidden():raise AssertionError('Python step entered')
    b[0].step=forbidden
    a[0].run(4);b[0].run(2);b[0].run(2)
    compare(a,b)
    assert b[0]._execution_plan.resident_state.import_count==0
    saved=b[1].runtime.current['forces'].clone()
    b[0].run(1)
    torch.testing.assert_close(saved,a[1].runtime.current['forces'],rtol=0,atol=1e-10)
    a[0].run(1);compare(a,b)


@pytest.mark.parametrize('ramp',[False,True])
def test_native_step_checkpoint_and_state_boundary(factory,tmp_path,ramp):
    a,b=factory(ramp=ramp),factory(ramp=ramp)
    a[0].initialize();b[0].prepare(backend='device')
    assert b[0]._execution_plan.execution_type=='resident'
    a[0].run(2);b[0].step();b[0].step();compare(a,b)
    path=tmp_path/'checkpoint.json'
    save_checkpoint(b[0],b[1],path,physical_id='fixture')
    c=factory(ramp=ramp)
    load_checkpoint(c[0],c[1],path,physical_id='fixture')
    assert c[0]._execution_plan is None
    a[0].run(2);b[0].run(2);c[0].run(2)
    compare(a,b);compare(b,c)
    # Replacement and in-place edits import only at the public boundary.
    for trajectory in (a,b):
        trajectory[0].state.p=trajectory[0].state.p.copy()*.99
        trajectory[0].state.m[0]*=1.01
    a[0].run(2);b[0].run(2);compare(a,b)
    b[0].prepare(False);b[0].run(1);a[0].run(1);compare(a,b)


def test_native_observer_order_and_failure_lock(factory):
    a,b=factory(),factory()
    events=[]
    def observe(sim):
        assert b[1].runtime.last_step==sim.step_count
        events.append(sim.step_count)
        sim.state.p*=.999
    b[0].observers=[observe]
    a[0].observers=[lambda sim: setattr(sim.state,'p',sim.state.p*.999)]
    b[0].prepare(backend='device')
    a[0].run(3);b[0].run(3)
    assert events==[1,2,3]
    compare(a,b)
    b[0].state.p[0,0]=cp.nan
    with pytest.raises(RuntimeError,match='finite'):b[0].run(1)
    assert b[0]._failed
    with pytest.raises(RuntimeError,match='fresh'):b[0].run(1)



def test_native_nondefault_stream_constraint_and_mutations(factory):
    from pydyn.constraints import RemoveCOMMomentum
    a,b=factory(),factory()
    for sim,_,_ in (a,b):sim.context.constraints=[RemoveCOMMomentum()]
    b[0].prepare(backend='device')
    a[0].run(3)
    stream=cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.Stream.null.record())
    with stream:b[0].run(3)
    stream.synchronize();compare(a,b)
    for sim,_,_ in (a,b):sim.state.atomic_number[0]+=1
    with pytest.raises(RuntimeError,match='species'):b[0].run(1)


def test_native_config_change_is_not_silently_ignored(factory):
    b=factory();b[0].prepare(backend='device')
    b[0].ensemble.barostat.components=('x',)
    with pytest.raises(RuntimeError,match='prepare'):b[0].run(1)



def test_native_geometry_edits_publish_before_observers_and_clear(factory,tmp_path):
    sim,bias,_=factory()
    calls=[]
    def move(s):s.state.r[0,0]+=.002
    def read(s):
        # Reading forces/checkpoint after the preceding mutation is a supported
        # boundary, not an unnotified in-step geometry modification.
        s.ensemble.force_evaluator.compute(s.state,s.conditions,properties=['forces'])
        save_checkpoint(s,bias,tmp_path/'callback.json',physical_id='fixture')
        calls.append(s.step_count)
    sim.observers=[move,read]
    sim.prepare(backend='device');sim.run(2)
    assert calls==[1,2] and bias.runtime.revision==3
    sim.state.r[0,0]+=.003
    sim.prepare(False)
    sim.observers=[]
    sim.run(1)
    assert bias.runtime.last_step==3


@pytest.mark.parametrize('components,couple',[(('x',),'none'),(('x','z'),'xz'),(('x','y','z'),'none')])
def test_native_normal_configurations(factory,components,couple):
    a,b=factory(),factory()
    for sim,_,_ in (a,b):
        config=BarostatConfig(components,couple,p_tau=.8)
        sim.ensemble=MTTKNPT(.1,config,sim.ensemble.force_evaluator)
        sim.context.target_stress=TargetStress.constant(dict.fromkeys(components,.01),unit='GPa')
    b[0].prepare(backend='device')
    assert b[0]._execution_plan.execution_type=='resident'
    a[0].run(4);b[0].run(4);compare(a,b)


def test_overridden_builtin_observer_keeps_per_step_calls(factory,monkeypatch):
    from pydyn.observers import HistoryRecorder
    sim,_,_=factory()
    calls=[]
    original=HistoryRecorder.__call__
    def customized(self,driver):
        calls.append(driver.step_count)
        return original(self,driver)
    monkeypatch.setattr(HistoryRecorder,'__call__',customized)
    sim.observers=[HistoryRecorder({},interval=10)]
    assert sim.prepare(backend='device')['execution_type']=='hybrid'
    sim.run(3)
    assert calls==[1,2,3]


@pytest.mark.parametrize('kind',['context','stress','schedule','constraint'])
def test_overridden_native_dependencies_fall_back(factory,monkeypatch,kind):
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.schedules import Constant
    sim,_,_=factory()
    if kind=='constraint':sim.context.constraints=[RemoveCOMMomentum()]
    owner,name={'context':(SimulationContext,'resolve'),'stress':(TargetStress,'resolve'),
                'schedule':(Constant,'value_at'),'constraint':(RemoveCOMMomentum,'apply')}[kind]
    original=getattr(owner,name)
    def customized(*args,**kwargs):return original(*args,**kwargs)
    monkeypatch.setattr(owner,name,customized)
    report=sim.prepare(backend='device')
    assert sim._execution_plan.resident_execution is None,report
    sim.run(1)


def test_schedule_implementation_change_invalidates_native_plan(factory,monkeypatch):
    from pydyn.schedules import Constant
    sim,_,_=factory()
    sim.prepare(backend='device')
    original=Constant.value_at
    monkeypatch.setattr(Constant,'value_at',lambda self,**kw:original(self,**kw))
    with pytest.raises(RuntimeError,match='configuration changed'):
        sim.run(1)
    assert sim.step_count==0


def test_active_umbrella_configuration_change_invalidates_plan(factory):
    sim,bias,_=factory()
    sim.prepare(backend='device')
    bias.runtime.runner.model.vectors.use_internal_dtype=True
    with pytest.raises(RuntimeError,match='configuration changed'):
        sim.run(1)
    assert sim.step_count==0


def test_attached_callbacks_keep_native_chunks_and_committed_state(factory):
    reference, resident = factory(), factory()
    observed = [[], []]
    for index, (sim, bias, _) in enumerate((reference, resident)):
        def adjust(driver, bias=bias, seen=observed[index]):
            assert bias.runtime.last_step == driver.step_count
            seen.append(('adjust', driver.step_count))
            driver.state.p *= .999
        def record(driver, seen=observed[index]):
            seen.append(('record', driver.step_count))
        sim.attach(adjust, interval=2)
        sim.attach(record, interval=3)
    assert resident[0].prepare(backend='device')['execution_type'] == 'resident'
    native = resident[0]._execution_plan.resident_execution
    run_chunk = native._run_chunk
    chunks = []
    def counted(steps):
        chunks.append(steps)
        run_chunk(steps)
    native._run_chunk = counted
    reference[0].run(7)
    resident[0].run(7)
    assert chunks == [2, 1, 1, 2, 1]
    assert observed[0] == observed[1] == [
        ('adjust', 2), ('record', 3), ('adjust', 4),
        ('adjust', 6), ('record', 6),
    ]
    compare(reference, resident)


def test_attached_callback_failure_stops_resident_at_due_step(factory):
    sim, bias, _ = factory()
    def fail(driver):
        raise ValueError('callback failure')
    sim.attach(fail, interval=3)
    sim.prepare(backend='device')
    with pytest.raises(ValueError, match='callback failure'):
        sim.run(7)
    assert sim.step_count == bias.runtime.last_step == 3
    with pytest.raises(RuntimeError, match='Failed'):
        sim.run(1)
