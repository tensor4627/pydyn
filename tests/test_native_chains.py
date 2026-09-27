from types import SimpleNamespace
import cupy as cp
import numpy as np
import pytest
from pydyn.constants import Constants
from pydyn.dynamics import _native_execution, _native_chains
from pydyn.dynamics.ensembles import nhc, _chain_kernels


@pytest.fixture
def native():
    module=_native_execution.load_native()
    if module is None or not hasattr(module,'ChainExecutor'):
        pytest.skip('Native chain extension not built')
    return module


def chain(length):
    return SimpleNamespace(eta=cp.zeros(length+1),p_eta=cp.zeros(length+1),Q=cp.arange(1,length+2,dtype=cp.float64))


def clone(obj):
    return SimpleNamespace(**{k:v.copy() if isinstance(v,cp.ndarray) else v for k,v in vars(obj).items()})


@pytest.mark.parametrize('length',[1,3,5])
@pytest.mark.parametrize('loops',[1,2])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
def test_atomic_exact_substeps(native,length,loops,dt):
    with cp.cuda.Stream(non_blocking=True) as stream:
        rng=np.random.default_rng(983)
        state=SimpleNamespace(N=259,p=cp.asarray(rng.normal(0,10,(259,3))),m=cp.asarray(rng.uniform(1,20,259)))
        old=clone(state);current=chain(length);reference=clone(current)
        times=[c*dt/loops for _ in range(loops) for c in nhc.FOURTH_ORDER_COEFFS]
        executor=native.ChainExecutor(state.N,length,times)
        assert executor.thermostat(state,current,3*state.N,.026,Constants.mv2_to_e)
        for d in times:
            factor=_chain_kernels.atomic_chain_step(old,reference,length,3*state.N,.026,d,Constants.mv2_to_e)
            old.p*=factor
        cp.testing.assert_array_equal(state.p,old.p)
        for key in ('eta','p_eta','Q'):cp.testing.assert_array_equal(getattr(current,key),getattr(reference,key))
        assert executor.call_count==1
        stream.synchronize()


@pytest.mark.parametrize('count',[1,2,3])
@pytest.mark.parametrize('loops',[1,3])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
def test_barostat_whole_loop_exact(native,count,loops,dt):
    with cp.cuda.Stream(non_blocking=True) as stream:
        current=SimpleNamespace(xi=cp.zeros(4),p_xi=cp.asarray([.1,.02,-.04,0.]),R=cp.ones(4),
                                box_p=cp.linspace(.1,.3,count),W=cp.linspace(1,3,count),pressure_dof=count)
        old=clone(current);times=[c*dt/loops for _ in range(loops) for c in nhc.FOURTH_ORDER_COEFFS]
        executor=native.ChainExecutor(259,3,times)
        assert executor.barostat(current,.026)
        for d in times:_chain_kernels.barostat_step(old,3,.026,d)
        for key in ('xi','p_xi','R','box_p','W'):cp.testing.assert_array_equal(getattr(current,key),getattr(old,key))
        stream.synchronize()


def test_layout_rejection_before_mutation(native):
    state=SimpleNamespace(N=3,p=cp.asfortranarray(cp.ones((3,3))),m=cp.ones(3));c=chain(3);before=clone(c)
    executor=native.ChainExecutor(3,3,[.001])
    assert not executor.thermostat(state,c,9,.026,Constants.mv2_to_e)
    assert executor.call_count==0
    for key in ('eta','p_eta','Q'):cp.testing.assert_array_equal(getattr(c,key),getattr(before,key))


def simulation():
    from pydyn import TargetStress
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from tests.test_npt_emt import make_copper_simulation
    return make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys('xyz',0.)),barostat=BarostatConfig.iso(1.))


def test_prepared_chain_selection_and_no_warmup_mutation(native):
    sim=simulation();sim.initialize()
    snapshots={name:clone(sim.state.get_extension(name)) for name in ('nh_thermostat','mttk_barostat')}
    report=sim.prepare();assert any('complete NPT' in x for x in report['optimized'])
    for name,old in snapshots.items():
        actual=sim.state.get_extension(name)
        for k,v in vars(old).items():
            if isinstance(v,cp.ndarray):cp.testing.assert_array_equal(v,getattr(actual,k))
    sim.run(2)
    assert len(sim._execution_plan.chain_executors)==4
    assert all(x.call_count==2 for x in sim._execution_plan.chain_executors)
    sim.ensemble.op_list[1][0]._scale_momenta=lambda *a:None
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)


def test_existing_override_falls_back(native):
    sim=simulation();op=sim.ensemble.op_list[1][0];original=op._scale_momenta;calls=[]
    def scale(*args):calls.append(1);return original(*args)
    op._scale_momenta=scale
    sim.prepare();sim.run(1)
    assert len(calls)==3
    assert len(sim._execution_plan.chain_executors)==3


def test_invalid_temperature_still_rejected(native):
    sim=simulation();sim.prepare()
    node=sim._execution_plan.nodes[1][0]
    with pytest.raises(ValueError):node(sim.state,SimpleNamespace(target_temp=-1),sim.dt*.5)


@pytest.mark.parametrize('kind', ['atomic', 'barostat'])
def test_unsupported_chain_storage_is_untouched(native, kind):
    executor = native.ChainExecutor(3, 3, [.001])
    if kind == 'atomic':
        state = SimpleNamespace(N=3, p=cp.ones((3, 3)), m=cp.ones(3))
        current = chain(3)
        current.Q = current.Q.astype(cp.float32)
        before = clone(current)
        assert not executor.thermostat(state, current, 9, .026, Constants.mv2_to_e)
        cp.testing.assert_array_equal(state.p, cp.ones((3, 3)))
    else:
        current = SimpleNamespace(xi=cp.zeros(4), p_xi=cp.ones(4), R=cp.ones(4),
                                  box_p=cp.ones(3), W=cp.ones(3, dtype=cp.float32),
                                  pressure_dof=3)
        before = clone(current)
        assert not executor.barostat(current, .026)
    for key, value in vars(before).items():
        if isinstance(value, cp.ndarray):
            cp.testing.assert_array_equal(getattr(current, key), value)
    assert executor.call_count == 0


def test_substep_weight_change_invalidates_plan(native, monkeypatch):
    sim = simulation()
    sim.prepare()
    monkeypatch.setattr(nhc, 'FOURTH_ORDER_COEFFS', (1., 0., 0.))
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(1)
