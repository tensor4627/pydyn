"""Atomic kinetic preparation retains the old sum and chain trajectories."""
from unittest.mock import patch
import cupy as cp
import pytest
from pydyn import SimulationContext
from pydyn.dynamics.ensembles import _chain_kernels as kernels
from pydyn.dynamics.ensembles.nhc import NoseHooverChainThermostatOp
from tools._thermostat_kinetic_reference import kinetic_path
from tests.test_chain_fusion import make_state


@pytest.mark.parametrize('n',[0,1,32,257,27648,262144])
def test_terms_and_sum_preserve_rounding(n):
    with cp.cuda.Stream(non_blocking=True) as stream:
        p=cp.sin(cp.arange(3*n,dtype=cp.float64)).reshape(n,3)*13
        mass=cp.linspace(.125,100.,n)
        expected=p**2/mass[:,None]
        actual=kernels._kinetic_terms(p,mass[:,None])
        cp.testing.assert_array_equal(actual,expected)
        cp.testing.assert_array_equal(cp.sum(actual),cp.sum(expected))
        stream.synchronize()


@pytest.mark.parametrize('chain,loops',[(1,1),(3,1),(5,2)])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
def test_atomic_chain_preparation_matches_old(chain,loops,dt):
    state=make_state()
    context=SimulationContext(target_temp=325.,constraints=[]).resolve(step=0,time=0.)
    op=NoseHooverChainThermostatOp(.2,tchain=chain,tloop=loops)
    op.extend_state(state,context)
    ext=state.get_extension('nh_thermostat')
    ext.p_eta[:-1]=cp.linspace(-.001,.002,chain)
    reference=state.copy()
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        for _ in range(5):op.apply(state,context,dt)
        stream.synchronize()
    with kinetic_path('separate'):
        for _ in range(5):op.apply(reference,context,dt)
    cp.testing.assert_allclose(state.p,reference.p,rtol=2e-13,atol=2e-14)
    for name in ['eta','p_eta','Q']:
        cp.testing.assert_allclose(getattr(ext,name),
            getattr(reference.get_extension('nh_thermostat'),name),rtol=2e-13,atol=2e-14)


@pytest.mark.parametrize('kind',['float32','strided','subclass','override'])
def test_unsupported_atomic_preparation_retains_reference(kind):
    state=make_state()
    cls=NoseHooverChainThermostatOp
    if kind=='subclass':
        class Custom(cls):pass
        cls=Custom
    op=cls(.2)
    context=SimulationContext(target_temp=300.,constraints=[]).resolve(step=0,time=0.)
    op.extend_state(state,context)
    if kind=='float32':state.p=state.p.astype(cp.float32)
    if kind=='strided':state.p=cp.ascontiguousarray(state.p.T).T
    if kind=='override':op._twice_kinetic_energy=lambda state:cp.asarray(1.,dtype=cp.float64)
    with patch.object(kernels,'_kinetic_terms',side_effect=AssertionError('unsafe fused terms')):
        op.apply(state,context,.001)
    assert bool(cp.isfinite(state.p).all())
