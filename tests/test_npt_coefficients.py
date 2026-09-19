"""Direct NPT coefficients retain the matrix flow and unit conversion order."""
from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.constants import Constants
from pydyn.dynamics.ensembles import _linear_kernels as kernels, npt
from pydyn.dynamics.ensembles.barostat import BarostatConfig


@pytest.mark.parametrize('components', [('x',), ('y',), ('z',), ('x','z'), ('x','y','z')])
@pytest.mark.parametrize('mode', ['box','position','momentum'])
@pytest.mark.parametrize('dt', [0., .001, -.001])
def test_flow_matches_matrix_reference(components, mode, dt):
    n=13
    config=BarostatConfig(components, p_tau=1.)
    barostat=SimpleNamespace(box_p=cp.asarray(np.linspace(-.02,.03,len(components))),
                            W=cp.asarray(np.linspace(1.,2.,len(components))))
    X=cp.arange((3 if mode=='box' else n)*3,dtype=cp.float64).reshape(-1,3)/7
    source=None if mode=='box' else cp.cos(X)
    mass=cp.linspace(2.,5.,n) if mode=='position' else None
    box=cp.asarray([[10.,1.,.3],[0.,9.,.1],[0.,0.,11.]])
    before=X.copy()
    rates=barostat.box_p/barostat.W
    A=config.rate_tensor(rates)
    b=None
    if mode=='position':b=source/mass[:,None]
    if mode=='momentum':
        correction=sum(rates[k] for k in range(len(components)))/(len(components)*n)
        A=-(A+correction*cp.eye(3));b=Constants.e_to_mv2*source
    expected=npt._configured_evolution(config,A,X,dt,b)
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        actual=kernels.direct_evolve(config,barostat,X,dt,box,n=n,mode=mode,
            source=source,masses=mass,force_scale=Constants.e_to_mv2)
        stream.synchronize()
    cp.testing.assert_allclose(actual,expected,rtol=2e-14,atol=2e-14)
    cp.testing.assert_array_equal(X,before)
    assert actual is not X


@pytest.mark.parametrize('layout', ['float32', 'strided', 'shear', 'override'])
def test_unsupported_inputs_fall_back(layout):
    config=BarostatConfig.iso(1.) if layout!='shear' else BarostatConfig.tri(1.)
    if layout=='override':config.rate_tensor=lambda r: cp.eye(3)
    b=SimpleNamespace(box_p=cp.zeros(len(config.components)),W=cp.ones(len(config.components)))
    X=cp.ones((3,3), dtype=cp.float32 if layout=='float32' else cp.float64)
    if layout=='strided':X=cp.ones((3,6))[:,::2]
    with patch.object(kernels, '_coefficients', side_effect=AssertionError('unsafe dispatch')):
        assert kernels.direct_evolve(config,b,X,.001,cp.eye(3),n=3,mode='box') is None
