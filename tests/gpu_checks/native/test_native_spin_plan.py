"""Real CuPy spin trajectories with explicit magnetic/RNG host boundaries."""
import cupy as cp
import numpy as np
import pytest
from ase.build import bulk
from pydyn import State, SimulationContext, TargetStress
from pydyn.state import SpinExtension, CanonicalSpinExtension
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import TSPINNVE, TSPINNVT, SpinLLG, SpinNVTNoseHoover, SpinMTTKNPT, BarostatConfig
from pydyn.forces import ForceEvaluator
from pydyn.forces.evaluator import ForceRegistry
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.heisenberg_force import HeisenbergForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import SPIN_TORQUES, MAGNETIC_ENERGY
from pydyn.neighbors.cuda_neighbor import CudaNeighborList


from tools._spin_fixture import make


@pytest.fixture(autouse=True)
def native_extension():
    pytest.importorskip('pydyn.dynamics._native_npt')


def compare(a,b):
    for key in ('r','p','box'):
        cp.testing.assert_allclose(getattr(a.state,key),getattr(b.state,key),atol=1e-10,rtol=0)
    for (name,left),(_,right) in zip(a.state.iter_extensions(),b.state.iter_extensions()):
        for key,value in vars(left).items():
            if isinstance(value,cp.ndarray):
                cp.testing.assert_allclose(value,getattr(right,key),atol=1e-10,rtol=0,err_msg=f'{name}.{key}')
    assert a.step_count==b.step_count


@pytest.mark.parametrize('kind',['tspin_nve','tspin_nvt','llg','spin_nvt','spin_npt'])
def test_layered_spin_trajectory(kind):
    if kind == 'spin_npt':
        from cupyx import geterr
        from pydyn.dynamics.ensembles import _work_kernels
        if cp.__version__ != '13.6.0' or not _work_kernels._KNOWN_LU or geterr()['linalg'] != 'ignore':
            pytest.skip('Pressure graph capture requires the verified CuPy 13.6 FP64 LU interface')
    a,b = make(kind),make(kind)
    a.initialize();b.initialize()
    initial = {(name,key):value.copy() for name,ext in b.state.iter_extensions()
               for key,value in vars(ext).items() if isinstance(value,cp.ndarray)}
    report = b.prepare(backend='device')
    assert report['execution_type']=='hybrid',report
    assert hasattr(b._execution_plan,'hybrid_execution'),report
    for (name,key),value in initial.items():
        cp.testing.assert_array_equal(value,getattr(b.state.get_extension(name),key))
    # Replace dispatch only after preparation; the execution graph may not call it.
    original = b.ensemble.step
    b.ensemble.step = lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('Python ensemble step'))
    b._execution_plan.expected = __import__('pydyn.dynamics._execution',fromlist=['signature']).signature(b)
    cp.random.seed(441);a.run(4)
    cp.random.seed(441);b.run(2);b.run(2)
    compare(a,b)
    executor = b._execution_plan.hybrid_execution
    assert executor.program.instruction_dispatches > 0
    if not kind.startswith('tspin'):
        sib_count = 1 if kind=='llg' else 2
        assert executor.counts['CuPy random draw']==4*sib_count
        assert executor.counts['independent predictor State.copy']==4*sib_count
    else:
        assert executor.counts['checked provider']==8
        assert not executor.counts['CuPy random draw']


def test_canonical_mask_and_inertia_boundaries():
    sim = make('tspin_nvt');sim.prepare(backend='device')
    sim.state.spin.active_mask[0] = True
    with pytest.raises(RuntimeError,match='mask|prepare'):sim.run(1)
    assert sim.step_count==0
    sim = make('tspin_nvt');sim.prepare(backend='device')
    sim.state.spin.inertias[1] = -1
    with pytest.raises(ValueError):sim.run(1)
    assert sim.step_count==0


def test_empty_canonical_domain():
    a,b = make('tspin_nve',empty=True),make('tspin_nve',empty=True)
    report = b.prepare(backend='device')
    assert report['execution_type']=='hybrid',report
    a.run(1);b.run(1);compare(a,b)
    with pytest.raises(ValueError,match='active'):make('tspin_nvt',empty=True).prepare(backend='device')


@pytest.mark.parametrize('kind',['tspin_nve','tspin_nvt','llg','spin_nvt','spin_npt'])
def test_no_runtime_python_numerical_apply(kind):
    if kind == 'spin_npt':
        from cupyx import geterr
        from pydyn.dynamics.ensembles import _work_kernels
        if cp.__version__ != '13.6.0' or not _work_kernels._KNOWN_LU or geterr()['linalg'] != 'ignore':
            pytest.skip('Pressure graph capture requires the verified CuPy 13.6 FP64 LU interface')
    import cProfile
    sim = make(kind);sim.prepare(backend='device')
    forbidden = {op.apply.__func__.__code__ for op,_ in sim.ensemble.op_list}
    profile = cProfile.Profile()
    profile.enable();sim.run(1);profile.disable()
    assert not any(entry.code in forbidden for entry in profile.getstats() if not isinstance(entry.code,str))


def test_sib_noise_and_predictor_order(monkeypatch):
    sim = make('llg')
    events = []
    evaluator = sim.ensemble.force_evaluator
    compute = evaluator.compute
    def checked(state,context,properties=None):
        events.append(('force','state' if state is sim.state else 'predictor'))
        return compute(state,context,properties=properties)
    evaluator.compute = checked
    draw = cp.random.randn
    def noise(*shape):
        events.append(('noise',shape))
        return draw(*shape)
    monkeypatch.setattr(cp.random,'randn',noise)
    sim.prepare(backend='device')
    assert events==[]
    sim.run(1)
    assert events==[('noise',(sim.state.N,3)),('force','state'),('force','predictor')]


def test_hybrid_failure_stops_without_replay():
    sim = make('tspin_nve')
    evaluator = sim.ensemble.force_evaluator
    compute = evaluator.compute
    calls = []
    def fail_second(state,context,properties=None):
        calls.append(1)
        if len(calls)==2:raise ValueError('magnetic boundary failed')
        return compute(state,context,properties=properties)
    evaluator.compute=fail_second
    sim.prepare(backend='device')
    with pytest.raises(ValueError,match='magnetic boundary'):sim.run(1)
    assert sim.step_count==0 and len(calls)==2
    with pytest.raises(RuntimeError):sim.run(1)
    assert len(calls)==2


def test_hybrid_replacement_history_and_clear():
    a,b=make('tspin_nvt'),make('tspin_nvt')
    b.prepare(backend='device')
    saved=b.state.spin.spins.copy()
    for sim in (a,b):
        sim.state.spin.inertias=sim.state.spin.inertias.copy()*1.1
        sim.run(2)
    compare(a,b)
    cp.testing.assert_array_equal(saved,make('tspin_nvt').state.spin.spins)
    b.prepare(False)
    a.run(2);b.run(2);compare(a,b)


@pytest.mark.parametrize('source_backend,target_backend',[('auto','device'),('device','auto')])
def test_canonical_owned_state_restore_across_modes(source_backend,target_backend):
    reference=make('tspin_nvt');source=make('tspin_nvt')
    source.prepare(backend=source_backend)
    reference.run(3);source.run(3)
    snapshot=source.state.copy()
    restored=make('tspin_nvt')
    restored.state=snapshot
    restored.step_count,restored.time=source.step_count,source.time
    restored.prepare(backend=target_backend)
    reference.run(3);source.run(3);restored.run(3)
    compare(reference,source);compare(reference,restored)


def test_reprepare_refreshes_canonical_active_dof():
    sim=make('tspin_nve');sim.prepare(backend='device')
    old=sim.state.spin.degrees_of_freedom
    sim.state.spin.active_mask[1]=False
    sim.state.spin.spins[1]=0.;sim.state.spin.momenta[1]=0.
    with pytest.raises(RuntimeError,match='mask|prepare'):sim.run(1)
    report=sim.prepare(backend='device')
    assert report['execution_type']=='hybrid'
    assert sim.state.spin.degrees_of_freedom==old-3
    sim.run(1)


def test_invalid_chain_is_rejected_before_any_graph_capture(monkeypatch):
    sim=make('tspin_nvt');sim.initialize()
    chain=sim.state.get_extension('tspin_nh_thermostat')
    original=chain.Q.copy();chain.Q=chain.Q[:2].copy()
    from pydyn.dynamics import _hybrid_execution
    captures=[]
    def forbidden(*args,**kwargs):
        captures.append(1)
        raise AssertionError('Unsafe capture before chain validation')
    with monkeypatch.context() as m:
        m.setattr(_hybrid_execution,'CapturedSegment',forbidden)
        with pytest.raises(ValueError,match='chain|shape'):sim.prepare(backend='device')
    assert captures==[] and sim.step_count==0
    chain.Q=original
    sim.prepare(backend='device');sim.run(1)


def test_canonical_nondefault_stream():
    a,b=make('tspin_nvt'),make('tspin_nvt')
    a.run(2)
    stream=cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        b.prepare(backend='device');b.run(2);compare(a,b)
    cp.cuda.get_current_stream().wait_event(stream.record())
