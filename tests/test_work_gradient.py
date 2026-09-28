"""Static external-work gradient retains LU, tensor algebra and fallback semantics."""
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from cupyx import errstate
from pydyn.dynamics.ensembles import _work_kernels
from pydyn.dynamics.ensembles.barostat_work import StaticExternalWork, external_work_gradient_tensor
from tools._work_gradient_reference import separate_gradient


def matrix(kind):
    if kind=='diagonal':return np.diag([2.,3.,5.])
    if kind=='skew':return np.array([[4.,.3,-.7],[.4,3.,.2],[.6,-.3,5.]])
    if kind=='pivot':return np.array([[0.,4.,2.],[5.,1.,.4],[-3.,2.,6.]])
    if kind=='left':return np.diag([-2.,3.,5.])
    if kind=='ill_conditioned':return np.array([[1.,1.,1.],[1.,1.+1e-12,1.],[1.,1.,1.+2e-12]])
    if kind=='singular':return np.array([[1.,2.,3.],[2.,4.,6.],[0.,1.,0.]])
    if kind=='zero':return np.zeros((3,3))
    result=np.eye(3);result[0,0]=np.nan if kind=='nan' else np.inf
    return result


@pytest.mark.parametrize('kind',['diagonal','skew','pivot','left','ill_conditioned','singular','zero','nan','inf'])
@pytest.mark.parametrize('pressure',[-.3,0.,.2])
@pytest.mark.parametrize('sigma_kind',['zero','symmetric','general'])
def test_gradient_exact_against_original(kind,pressure,sigma_kind):
    rng=np.random.default_rng(43)
    with cp.cuda.Stream(non_blocking=True) as stream:
        h=cp.asarray(matrix(kind));sigma=cp.asarray(rng.normal(size=(3,3)))
        if sigma_kind=='zero':sigma[:]=0
        if sigma_kind=='symmetric':sigma=(sigma+sigma.T)/2
        work=StaticExternalWork(h.copy(),cp.asarray(1.),sigma.copy(),pressure,sigma)
        h0=h.copy();s0=sigma.copy()
        expected=separate_gradient(work,h);actual=external_work_gradient_tensor(work,h)
        cp.testing.assert_array_equal(actual,expected)
        cp.testing.assert_array_equal(h,h0);cp.testing.assert_array_equal(sigma,s0)
        assert actual.data.ptr!=h.data.ptr and actual.data.ptr!=sigma.data.ptr
        stream.synchronize()


@pytest.mark.parametrize('kind',['strided','float32_sigma','custom_work','nonfinite_pressure','unknown_lu','linalg_raise'])
def test_unsupported_path_retains_generic(kind):
    h=cp.eye(3)*4;sigma=cp.eye(3)
    work=StaticExternalWork(h,cp.asarray(64.),sigma,.2,sigma)
    if kind=='strided':work.deviatoric_sigma=cp.ones((3,6))[:,::2]
    if kind=='float32_sigma':work.deviatoric_sigma=sigma.astype(cp.float32)
    if kind=='custom_work':
        class CustomWork(StaticExternalWork):pass
        work=CustomWork(h,cp.asarray(64.),sigma,.2,sigma)
    if kind=='nonfinite_pressure':work.hydrostatic_pressure=float('inf')
    from contextlib import ExitStack
    with ExitStack() as stack:
        if kind=='unknown_lu':stack.enter_context(patch.object(_work_kernels,'_KNOWN_LU',False))
        if kind=='linalg_raise':stack.enter_context(errstate(linalg='raise'))
        assert _work_kernels.gradient(work,h) is None
        with patch.object(_work_kernels,'_gradient',side_effect=AssertionError('unexpected fusion')):
            cp.testing.assert_array_equal(external_work_gradient_tensor(work,h),separate_gradient(work,h))


def test_mutation_and_owned_output():
    h=cp.eye(3)*4;sigma=cp.eye(3)
    work=StaticExternalWork(h,cp.asarray(64.),sigma,.2,sigma)
    first=external_work_gradient_tensor(work,h);saved=first.copy()
    h[1,0]=.3;work.deviatoric_sigma[0,1]=.4;work.hydrostatic_pressure=.5
    second=external_work_gradient_tensor(work,h)
    cp.testing.assert_array_equal(second,separate_gradient(work,h))
    cp.testing.assert_array_equal(first,saved)


@pytest.mark.parametrize('mode', ['nonhydrostatic_shear', 'ramp'])
def test_full_trajectory_matches_original(mode):
    from pydyn import TargetStress
    from pydyn.schedules import LinearRamp
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from tests.test_npt_emt import make_copper_simulation
    from tools._work_gradient_reference import gradient_path
    if mode == 'ramp':
        ramp = LinearRamp(0., 20., 0., .1)
        stress = TargetStress({'x': ramp, 'y': ramp}, unit='GPa')
        config = BarostatConfig(('x', 'y'), 'xy', .05)
    else:
        stress = TargetStress.constant({'x': 1., 'y': 2., 'z': 3., 'xy': .1}, unit='GPa')
        config = BarostatConfig(('x', 'y', 'z', 'xy'), 'none', .05)
    fast = make_copper_simulation(target_stress=stress, barostat=config)
    fast.run(40)
    with gradient_path('separate'):
        reference = make_copper_simulation(target_stress=stress, barostat=config)
        reference.run(40)
    for name in ['r', 'p', 'box']:
        cp.testing.assert_allclose(getattr(fast.state, name), getattr(reference.state, name),
                                   rtol=1e-11, atol=1e-11)
    for descriptor, fields in [('nh_thermostat', ['eta', 'p_eta']),
                               ('mttk_barostat', ['xi', 'p_xi', 'box_p'])]:
        for name in fields:
            cp.testing.assert_allclose(getattr(fast.state.get_extension(descriptor), name),
                getattr(reference.state.get_extension(descriptor), name), rtol=1e-11, atol=1e-11)


def test_supported_dispatch_does_not_call_generic_determinant():
    h = cp.asarray(matrix('skew'))
    work = StaticExternalWork(h, cp.asarray(1.), cp.eye(3), .2, cp.eye(3))
    expected = separate_gradient(work, h)
    with patch.object(cp.linalg, 'det', side_effect=AssertionError('generic determinant')):
        cp.testing.assert_array_equal(external_work_gradient_tensor(work, h), expected)


@pytest.mark.parametrize('kind', ['container', 'shape', 'dtype', 'layout'])
def test_bad_packet_falls_back(kind):
    h = cp.eye(3)
    work = StaticExternalWork(h, cp.asarray(1.), h, .2, h)
    expected = separate_gradient(work, h)
    original = _work_kernels._LU
    def changed_lu(a_t, dtype):
        lu, piv, info = original(a_t, dtype)
        if kind == 'container': return [lu, piv, info]
        if kind == 'shape': piv = piv.reshape(1, 3)
        if kind == 'dtype': piv = piv.astype(cp.int64)
        if kind == 'layout': lu = cp.asfortranarray(lu)
        return lu, piv, info
    with patch.object(_work_kernels, '_LU', new=changed_lu), \
         patch.object(_work_kernels._decomposition, '_lu_factor', new=changed_lu):
        assert _work_kernels.gradient(work, h) is None
        # Only the fusion adapter sees the changed private packet. The generic
        # fallback remains the library's own determinant implementation.
        with patch.object(cp.linalg, 'det', new=lambda box: cp.asarray(1.)):
            cp.testing.assert_array_equal(external_work_gradient_tensor(work, h), expected)
