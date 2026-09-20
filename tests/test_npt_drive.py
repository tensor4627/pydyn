"""Cell momentum fusion preserves built-in component and coupling semantics."""
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.dynamics.ensembles import _drive_kernels as kernels
from pydyn.dynamics.ensembles.barostat import BarostatConfig

CONFIGS=[(('x',),'none'),(('y',),'none'),(('z',),'none'),(('x','z'),'none'),
         (('x','y','z'),'none'),(('x','y'),'xy'),(('x','z'),'xz'),
         (('y','z'),'yz'),(('x','y','z'),'xyz'),(('xy',),'none'),
         (('x','y','z','xy','xz','yz'),'none')]


@pytest.mark.parametrize('physical',[False,True])
@pytest.mark.parametrize('components,couple',CONFIGS)
@pytest.mark.parametrize('mode',['static','dynamic'])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
def test_drive_is_exact_component_reference(components,couple,mode,dt,physical):
    config=BarostatConfig(components,couple,p_tau=1.)
    with cp.cuda.Stream(non_blocking=True) as stream:
        rng=np.random.default_rng(617)
        total=cp.asarray(rng.normal(size=(3,3)))
        kinetic=cp.asarray(rng.normal(size=(3,3)))
        gradient=cp.asarray(rng.normal(size=(3,3)))
        p=cp.asarray(rng.normal(size=len(components)));expected=p.copy()
        original=[a.copy() for a in [total,kinetic,gradient]]
        volume=cp.asarray(123.7)
        target={c:float(v) for c,v in zip(components,rng.normal(size=len(components)))}
        # Retained CuPy component arithmetic, using separate owned temporaries.
        drives=config.component_values(total+kinetic if physical else total.copy())
        external=config.component_values(gradient)
        for c in components:drives[c]-=external[c] if mode=='static' else volume*target[c]
        normals=config.active_normal_components
        if normals:
            normal=config.component_values(kinetic)
            correction=sum(normal[c] for c in normals)/(len(normals)*17)
            for c in normals:drives[c]+=correction
        drives=config.coupled_values(drives)
        expected+=dt*cp.asarray([drives[c] for c in components])
        options={'gradient':gradient} if mode=='static' else {'volume':volume,'target':target}
        assert kernels.update(config,total,kinetic,p,17,dt,physical=physical,**options)
        cp.testing.assert_array_equal(p,expected)
        for a,b in zip([total,kinetic,gradient],original):cp.testing.assert_array_equal(a,b)
        stream.synchronize()


@pytest.mark.parametrize('kind',['float32','strided','subclass','override','empty','target'])
def test_unsupported_drive_falls_back_without_writes(kind):
    config=BarostatConfig.iso(1.)
    if kind=='subclass':
        class Custom(BarostatConfig):pass
        config=Custom.iso(1.)
    if kind=='override':config.coupled_values=lambda values:values
    total=cp.eye(3);kinetic=cp.eye(3);gradient=cp.eye(3);p=cp.ones(3)
    if kind=='float32':kinetic=kinetic.astype(cp.float32)
    if kind=='strided':kinetic=cp.ones((3,6))[:,::2]
    options={'gradient':gradient}
    if kind=='target':options={'volume':cp.asarray(1.),'target':{'x':cp.asarray(1.),'y':1.,'z':1.}}
    with patch.object(kernels,'_update',side_effect=AssertionError('unsafe drive dispatch')):
        assert not kernels.update(config,total,kinetic,p,0 if kind=='empty' else 3,.001,**options)
    cp.testing.assert_array_equal(p,cp.ones(3))


@pytest.mark.parametrize('mode',['nonhydrostatic_shear','ramp'])
def test_drive_reference_trajectory_with_external_work_and_schedule(mode):
    from pydyn import TargetStress
    from pydyn.schedules import LinearRamp
    from tests.test_npt_emt import make_copper_simulation
    from tools._npt_drive_reference import drive_path
    if mode=='ramp':
        ramp=LinearRamp(0.,20.,0.,.1)
        stress=TargetStress({'x':ramp,'y':ramp},unit='GPa')
        config=BarostatConfig(('x','y'),'xy',.05)
    else:
        stress=TargetStress.constant({'x':1.,'y':2.,'z':3.,'xy':.1},unit='GPa')
        config=BarostatConfig(('x','y','z','xy'),'none',.05)
    fast=make_copper_simulation(target_stress=stress,barostat=config)
    fast.run(40)
    with drive_path('components'):
        reference=make_copper_simulation(target_stress=stress,barostat=config)
        reference.run(40)
    for name in ['r','p','box']:
        cp.testing.assert_allclose(getattr(fast.state,name),getattr(reference.state,name),
                                   rtol=1e-11,atol=1e-11)
    for descriptor,fields in [('nh_thermostat',['eta','p_eta']),
                              ('mttk_barostat',['xi','p_xi','box_p'])]:
        for name in fields:
            cp.testing.assert_allclose(getattr(fast.state.get_extension(descriptor),name),
                getattr(reference.state.get_extension(descriptor),name),rtol=1e-11,atol=1e-11)


def test_class_component_override_retains_fallback(monkeypatch):
    original = BarostatConfig.component_values
    monkeypatch.setattr(BarostatConfig, 'component_values', lambda self, value: original(self, value))
    config = BarostatConfig.iso(1.)
    assert not kernels.builtin_components(config)
    p = cp.ones(3)
    assert not kernels.update(config, cp.eye(3), cp.eye(3), p, 3, .001,
                              gradient=cp.eye(3), physical=True)
    cp.testing.assert_array_equal(p, cp.ones(3))
