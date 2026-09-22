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


def make(kind, empty=False):
    pytest.importorskip('pydyn.dynamics._native_npt')
    atoms = bulk('Cu',cubic=True)*(2,2,2)
    state = State().from_atoms(atoms)
    rng = np.random.default_rng(913)
    state.p = cp.asarray(rng.normal(0,1.,(state.N,3)))
    moments = cp.asarray(rng.normal(0,1.,(state.N,3)))
    if kind.startswith('tspin'):
        mask = cp.arange(state.N)%3!=0
        if empty: mask[:] = False
        momenta = cp.asarray(rng.normal(0,.2,(state.N,3)))
        moments[~mask]=0.;momenta[~mask]=0.
        state.register_extension(CanonicalSpinExtension(moments,momenta,cp.ones(state.N),mask))
        evaluator = ForceEvaluator.from_model(LandauHeisenbergForceModel(a=.7,b=.1,J=.01,cutoff=3.,neighbor_list=CudaNeighborList(state.N,64,3.)))
        ensemble = TSPINNVE(evaluator) if kind=='tspin_nve' else TSPINNVT(.1,evaluator)
    else:
        state.register_extension(SpinExtension(moments))
        magnetic = HeisenbergForceModel(J=.01,cutoff=3.,neighbor_list=CudaNeighborList(state.N,64,3.))
        registry = ForceRegistry.from_model(EMTForceModel())
        registry.register([SPIN_TORQUES,MAGNETIC_ENERGY],magnetic)
        evaluator = ForceEvaluator(registry)
        ensemble = (SpinLLG(evaluator) if kind=='llg' else SpinNVTNoseHoover(.1,evaluator)
                    if kind=='spin_nvt' else SpinMTTKNPT(.1,BarostatConfig.iso(1.),evaluator))
    context = SimulationContext(target_temp=300.,constraints=[],target_stress=TargetStress(dict.fromkeys(('x','y','z'),0.),unit='GPa'))
    return Simulation(state,context,1e-5,[],ensemble)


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
