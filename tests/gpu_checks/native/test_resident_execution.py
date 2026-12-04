"""Resident PyDyn integration with externally supplied physical NEP inputs."""
import os
import gc
import cupy as cp
import numpy as np
import pytest
from ase.build import bulk
from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import Simulation, MTTKNPT
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.neighbors import SharedNeighborList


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
        SharedNeighborList.bind({'nep': physical}, skin=.3)
        evaluator=ForceEvaluator.from_model(physical)
        ensemble=MTTKNPT(.1,BarostatConfig.iso(1.),evaluator)
        from pydyn.schedules import LinearRamp
        context=SimulationContext(target_temp=LinearRamp(300.,310.,0.,.01) if ramp else 300.,constraints=[],
            target_stress=TargetStress(dict.fromkeys(('x','y','z'),LinearRamp(0.,.01,0.,.01) if ramp else 0.),unit='GPa'))
        sim=Simulation(state,context,.001,[],ensemble)
        return sim,physical
    yield make
    gc.collect();cp.cuda.runtime.deviceSynchronize();cp.get_default_memory_pool().free_all_blocks()


def compare(a,b):
    for name in ('r','p','box'):
        cp.testing.assert_allclose(getattr(a[0].state,name),getattr(b[0].state,name),rtol=0,atol=1e-10)
    for (_,x),(_,y) in zip(a[0].state.iter_extensions(),b[0].state.iter_extensions()):
        for k,v in vars(x).items():
            if isinstance(v,cp.ndarray):cp.testing.assert_allclose(v,getattr(y,k),rtol=0,atol=1e-10)
    assert a[0].step_count == b[0].step_count


def restore_full_step(source, target):
    from pydyn.checkpoint import collect_component_state, restore_component_state

    target.state = source.state.copy()
    target.step_count, target.time = source.step_count, source.time
    target._resolve_conditions()
    restore_component_state(target, collect_component_state(source))


def test_resident_native_loop_and_segmented_calls(factory):
    a,b=factory(),factory()
    a[0].initialize();b[0].initialize()
    initial=b[0].state.copy()
    report=b[0].prepare(backend='device')
    assert report['execution_type']=='resident',report
    cp.testing.assert_array_equal(initial.p,b[0].state.p)
    # A native run must not accidentally use the Python step loop.
    def forbidden():raise AssertionError('Python step entered')
    b[0].step=forbidden
    a[0].run(4);b[0].run(2);b[0].run(2)
    compare(a,b)
    assert b[0]._execution_plan.resident_state.import_count == 0
    b[0].run(1)
    a[0].run(1);compare(a,b)


@pytest.mark.parametrize('ramp',[False,True])
def test_native_step_checkpoint_and_state_boundary(factory,ramp):
    a,b=factory(ramp=ramp),factory(ramp=ramp)
    a[0].initialize();b[0].prepare(backend='device')
    assert b[0]._execution_plan.execution_type=='resident'
    a[0].run(2);b[0].step();b[0].step();compare(a,b)
    c=factory(ramp=ramp)
    restore_full_step(b[0], c[0])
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
    for sim,_ in (a,b):sim.context.constraints=[RemoveCOMMomentum()]
    b[0].prepare(backend='device')
    a[0].run(3)
    stream=cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.Stream.null.record())
    with stream:b[0].run(3)
    stream.synchronize();compare(a,b)
    for sim,_ in (a,b):sim.state.atomic_number[0]+=1
    with pytest.raises(RuntimeError,match='species'):b[0].run(1)


def test_native_config_change_is_not_silently_ignored(factory):
    b=factory();b[0].prepare(backend='device')
    b[0].ensemble.barostat.components=('x',)
    with pytest.raises(RuntimeError,match='prepare'):b[0].run(1)



@pytest.mark.parametrize('components,couple',[(('x',),'none'),(('x','z'),'xz'),(('x','y','z'),'none')])
def test_native_normal_configurations(factory,components,couple):
    a,b=factory(),factory()
    for sim,_ in (a,b):
        config=BarostatConfig(components,couple,p_tau=.8)
        sim.ensemble=MTTKNPT(.1,config,sim.ensemble.force_evaluator)
        sim.context.target_stress=TargetStress.constant(dict.fromkeys(components,.01),unit='GPa')
    b[0].prepare(backend='device')
    assert b[0]._execution_plan.execution_type=='resident'
    a[0].run(4);b[0].run(4);compare(a,b)


def test_overridden_builtin_observer_keeps_per_step_calls(factory,monkeypatch):
    from pydyn.observers import HistoryRecorder
    sim,_=factory()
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
    sim,_=factory()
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
    sim,_=factory()
    sim.prepare(backend='device')
    original=Constant.value_at
    monkeypatch.setattr(Constant,'value_at',lambda self,**kw:original(self,**kw))
    with pytest.raises(RuntimeError,match='configuration changed'):
        sim.run(1)
    assert sim.step_count==0


def test_resident_graph_cyclic_clear_waits_for_async_work():
    from types import SimpleNamespace
    _native_npt = pytest.importorskip('pydyn.dynamics._native_npt')
    from pydyn.dynamics._device_execution import ResidentThermostatGraph
    state=SimpleNamespace(N=32,p=cp.ones((32,3)),m=cp.ones(32))
    chain=SimpleNamespace(eta=cp.zeros(4),p_eta=cp.zeros(4),Q=cp.ones(4))
    stream=cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        graph=ResidentThermostatGraph(_native_npt,state,chain,3,[.001])
        graph.thermostat(state,chain,96.,.026,1.)
        graph.cycle=graph
        del graph
        gc.collect()
    # Destruction must complete queued writes even after cyclic GC. Reading on
    # the default stream here intentionally adds no producer event dependency.
    assert bool(cp.isfinite(state.p).all())
    assert bool(cp.any(state.p!=1.))


def test_resident_graph_stream_switch_orders_parameter_writes():
    from types import SimpleNamespace
    _native_npt = pytest.importorskip('pydyn.dynamics._native_npt')
    from pydyn.dynamics._device_execution import ResidentThermostatGraph
    states=[];chains=[];graphs=[]
    for _ in range(2):
        state=SimpleNamespace(N=8192,p=cp.ones((8192,3)),m=cp.ones(8192))
        chain=SimpleNamespace(eta=cp.zeros(4),p_eta=cp.zeros(4),Q=cp.ones(4)*1000)
        states.append(state);chains.append(chain)
        graphs.append(ResidentThermostatGraph(_native_npt,state,chain,3,[.001]))
    streams=[cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    ready=cp.cuda.get_current_stream().record()
    for stream in streams:stream.wait_event(ready)
    for step in range(8):
        graphs[0].thermostat(states[0],chains[0],24576.,.02+.01*step,1.)
        with streams[step%2]:
            graphs[1].thermostat(states[1],chains[1],24576.,.02+.01*step,1.)
    for graph in graphs:graph.graph.synchronize()
    cp.testing.assert_array_equal(states[0].p,states[1].p)
    for name in ('eta','p_eta'):
        cp.testing.assert_array_equal(getattr(chains[0],name),getattr(chains[1],name))


def test_attached_callbacks_keep_native_chunks_and_committed_state(factory):
    reference, resident = factory(), factory()
    observed = [[], []]
    for index, (sim, _) in enumerate((reference, resident)):
        def adjust(driver, seen=observed[index]):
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
    reference, resident = factory(), factory()
    events = [[], []]
    for (sim, _), observed in zip((reference, resident), events):
        def fail(driver, observed=observed):
            observed.append(driver.step_count)
            raise ValueError('callback failure')
        sim.attach(fail, interval=3)
    report = resident[0].prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    for sim, _ in (reference, resident):
        with pytest.raises(ValueError, match='callback failure'):
            sim.run(7)
        assert sim.step_count == 3
        # The completed step was published before this ordinary observer failed.
        sim.run(1)
        assert sim.step_count == 4
    assert events == [[3], [3]]
    compare(reference, resident)
