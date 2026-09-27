from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.constants import Constants
from pydyn import TargetStress
from pydyn.dynamics import _npt_fusion as fusion
from pydyn.dynamics.ensembles import _linear_kernels as reference
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from tests.test_npt_emt import make_copper_simulation


@pytest.mark.parametrize('components',[('x',),('y',),('z',),('x','z'),('x','y','z')])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
@pytest.mark.parametrize('zero',[False,True])
def test_fused_matches_separate(components,dt,zero):
    with cp.cuda.Stream(non_blocking=True) as stream:
        n=13;config=BarostatConfig(components)
        state=SimpleNamespace(N=n,r=cp.arange(n*3,dtype=cp.float64).reshape(n,3)/7,
            p=cp.ones((n,3)),m=cp.linspace(2,5,n),box=cp.eye(3)*20)
        chain=SimpleNamespace(box_p=cp.asarray(np.linspace(-.2,.3,len(components)))*(not zero),W=cp.ones(len(components)))
        forces=cp.cos(state.r);before=[a.copy() for a in (state.p,state.r,forces)]
        p=reference.direct_evolve(config,chain,state.p,dt,state.box,n=n,mode='momentum',source=forces,force_scale=Constants.e_to_mv2)
        r=reference.direct_evolve(config,chain,state.r,2*dt,state.box,n=n,mode='position',source=p,masses=state.m)
        actual=fusion.flow(config,state,chain,forces,dt,2*dt)
        cp.testing.assert_array_equal(actual[0],p);cp.testing.assert_array_equal(actual[1],r)
        for a,b in zip((state.p,state.r,forces),before):cp.testing.assert_array_equal(a,b)
        stream.synchronize()


@pytest.mark.parametrize('config',[BarostatConfig.iso(1.),BarostatConfig.aniso(1.),BarostatConfig(('x','z'))])
def test_prepared_npt_trajectory(config):
    target=TargetStress.constant(dict.fromkeys(config.components,0.))
    fast=make_copper_simulation(target_stress=target,barostat=config)
    fast.initialize();p=fast.state.p.copy();r=fast.state.r.copy()
    report=fast.prepare();assert any('momentum half-step' in x for x in report['optimized'])
    cp.testing.assert_array_equal(fast.state.p,p);cp.testing.assert_array_equal(fast.state.r,r)
    fast.run(10)
    old=make_copper_simulation(target_stress=target,barostat=config)
    old.run(10)
    for name in ('r','p','box'):
        cp.testing.assert_allclose(getattr(fast.state,name),getattr(old.state,name),rtol=1e-11,atol=1e-11)


@pytest.mark.parametrize('kind',['shear','hook','operator','storage'])
def test_compile_fallback(kind):
    config=BarostatConfig.tri(1.) if kind=='shear' else BarostatConfig.iso(1.)
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys(config.components,0.)),barostat=config)
    sim.initialize()
    if kind=='hook':sim.hooks=[SimpleNamespace(geometry_changed=lambda *a:None)]
    if kind=='operator':sim.ensemble.op_list[3][0].apply=lambda *a:None
    if kind=='storage':sim.state.r=cp.asfortranarray(sim.state.r)
    report=sim.prepare();assert not any('momentum half-step' in x for x in report['optimized'])


def test_unsupported_force_storage_reuses_evaluation():
    config=BarostatConfig.iso(1.)
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys(config.components,0.)),barostat=config)
    sim.initialize();fragment=fusion.compile_fragment(sim);assert fragment is not None
    evaluator=sim.ensemble.force_evaluator;original=evaluator.compute;calls=[]
    def strided(*args,**kw):
        calls.append(1);result=dict(original(*args,**kw))
        result['forces']=cp.asfortranarray(result['forces'])
        return result
    with patch.object(evaluator,'compute',new=strided):fragment(sim.state,sim.conditions,sim.dt*.5)
    assert len(calls)==1
