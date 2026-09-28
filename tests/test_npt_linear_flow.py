"""Diagonal NPT flow versus spectral and independent scalar solutions."""
from unittest.mock import patch

import cupy as cp
import numpy as np
import pytest

from pydyn import TargetStress
from pydyn.dynamics.ensembles import npt, _linear_kernels
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from tests.test_npt_emt import make_copper_simulation


@pytest.mark.parametrize('rates', [[0., 0., 0.], [1e-14, -1e-14, 0.],
                                  [.2, -.3, .1], [.2, .2, .2]])
@pytest.mark.parametrize('dt', [0., .001, -.001, 1.])
@pytest.mark.parametrize('affine', [False, True])
def test_diagonal_flow(rates, dt, affine):
    rng = np.random.default_rng(74)
    x = rng.normal(size=(13, 6))[:, ::2]
    b = rng.normal(size=x.shape) if affine else None
    A, X = cp.diag(cp.asarray(rates)), cp.asarray(x)
    # Noncontiguous storage, non-default stream, and borrowed-input ownership.
    storage = cp.zeros((13, 6)); storage[:, ::2] = X; X = storage[:, ::2]
    B = None if b is None else cp.asarray(b)
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        actual = npt._configured_evolution(BarostatConfig.aniso(1.), A, X, dt, B)
        stream.synchronize()
    ref = npt.solve_linear_evolution(A, X, dt, B)
    z = np.asarray(rates)*dt
    rel = np.ones(3)
    np.divide(np.expm1(z), z, out=rel, where=z != 0)
    expected = x*np.exp(z) + (0 if b is None else dt*b*rel)
    np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=2e-14, atol=2e-14)
    cp.testing.assert_allclose(actual, ref, rtol=2e-14, atol=2e-14)
    cp.testing.assert_array_equal(X, cp.asarray(x))
    if b is not None:
        cp.testing.assert_array_equal(B, cp.asarray(b))


@pytest.mark.parametrize('kind', ['shear', 'float32', 'custom'])
def test_fallback(kind):
    class Custom(BarostatConfig):
        pass
    config = (BarostatConfig.tri(1.) if kind == 'shear' else
              Custom(('x',), p_tau=1.) if kind == 'custom' else BarostatConfig.iso(1.))
    dtype = cp.float32 if kind == 'float32' else cp.float64
    A = cp.asarray([[.1, .04, 0.], [.04, -.1, 0.], [0., 0., .2]], dtype=dtype)
    X = cp.ones((4, 3), dtype=dtype)
    with patch.object(_linear_kernels, 'evolve', side_effect=AssertionError('unsafe dispatch')):
        actual = npt._configured_evolution(config, A, X, .01)
    cp.testing.assert_array_equal(actual, npt.solve_linear_evolution(A, X, .01))


@pytest.mark.parametrize('override', ['instance', 'class'])
def test_overridden_rate_tensor_preserves_shear(monkeypatch, override):
    config = BarostatConfig.aniso(1.)
    rate = cp.asarray([[0., .2, 0.], [.2, 0., 0.], [0., 0., 0.]])
    if override == 'instance':
        config.rate_tensor = lambda rates: rate
    else:
        monkeypatch.setattr(BarostatConfig, 'rate_tensor', lambda self, rates: rate)
    actual = npt._configured_evolution(config, config.rate_tensor(cp.zeros(3)), cp.eye(3), .5)
    expected = npt.solve_linear_evolution(rate, cp.eye(3), .5)
    cp.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert float(actual[0, 1]) > .1


@pytest.mark.parametrize('components,couple', [(('x','y','z'), 'xyz'),
    (('x','y','z'), 'none'), (('x',), 'none'), (('x','y'), 'xy'),
    (('x','y','z','xy'), 'none')])
def test_npt_flow_trajectory(components, couple):
    config = BarostatConfig(components, couple, .05)
    target = TargetStress.constant({c: (1. if len(c) == 1 else .1) for c in components})
    fast = make_copper_simulation(target_stress=target, barostat=config)
    fast.run(40)
    with patch.object(_linear_kernels, 'compatible', return_value=False):
        ref = make_copper_simulation(target_stress=target, barostat=config)
        ref.run(40)
    for field in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(fast.state, field), getattr(ref.state, field),
                                   rtol=1e-11, atol=1e-11)
    for ext, fields in [('nh_thermostat', ('eta', 'p_eta')),
                        ('mttk_barostat', ('xi', 'p_xi', 'box_p'))]:
        for field in fields:
            cp.testing.assert_allclose(getattr(fast.state.get_extension(ext), field),
                getattr(ref.state.get_extension(ext), field), rtol=1e-11, atol=1e-11)
