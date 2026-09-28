"""Compare fused chains with the retained recurrence, including full NPT motion."""
from unittest.mock import patch

import cupy as cp
import pytest

from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics.ensembles import _chain_kernels
from pydyn.dynamics.ensembles.nhc import NoseHooverChainThermostatOp, MTTKNPTBarostatOp
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from tests.test_npt_emt import make_copper_simulation


def make_state():
    return State(r=cp.zeros((2, 3)), p=cp.asarray([[.25, -.5, .75], [-.2, .4, -.6]]),
                 m=cp.asarray([1.5, 2.5]), box=cp.eye(3)*10,
                 atomic_number=cp.asarray([1, 1]), pbc=cp.ones(3, dtype=bool))


@pytest.mark.parametrize('kind', ['atomic', 'barostat'])
@pytest.mark.parametrize('chain,loops', [(1, 1), (3, 1), (5, 2)])
@pytest.mark.parametrize('dt', [.001, -.001])
def test_chain_matches_reference(kind, chain, loops, dt):
    state = make_state()
    context = SimulationContext(target_temp=325., constraints=[],
        target_stress=TargetStress.constant({'x': 0., 'y': 0., 'z': 0.})).resolve(step=0, time=0.)
    if kind == 'atomic':
        op = NoseHooverChainThermostatOp(.2, tchain=chain, tloop=loops)
        descriptor, fields = 'nh_thermostat', ('eta', 'p_eta', 'Q')
    else:
        op = MTTKNPTBarostatOp(BarostatConfig.iso(.5), pchain=chain, ploop=loops)
        descriptor, fields = 'mttk_barostat', ('xi', 'p_xi', 'R', 'box_p', 'W')
    op.extend_state(state, context)
    ext = state.get_extension(descriptor)
    getattr(ext, fields[0])[:-1] = cp.linspace(-.03, .02, chain)
    getattr(ext, fields[1])[:-1] = cp.linspace(-.001, .002, chain)
    if kind == 'barostat':
        ext.box_p[:] = cp.linspace(.001, .003, ext.box_p.size)
    reference = state.copy()
    cp.cuda.get_current_stream().synchronize()
    # Exercise a non-default stream too; kernels must obey CuPy stream ordering.
    with cp.cuda.Stream(non_blocking=True) as stream:
        for _ in range(5):
            op.apply(state, context, dt)
        stream.synchronize()
    with patch.object(_chain_kernels, 'compatible', return_value=False):
        for _ in range(5):
            op.apply(reference, context, dt)
    cp.testing.assert_allclose(state.p, reference.p, rtol=2e-13, atol=2e-14)
    for field in fields:
        cp.testing.assert_allclose(getattr(ext, field),
            getattr(reference.get_extension(descriptor), field), rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize('layout', ['float32', 'strided'])
def test_chain_falls_back_for_other_storage(layout):
    state = make_state()
    context = SimulationContext(target_temp=300., constraints=[]).resolve(step=0, time=0.)
    op = NoseHooverChainThermostatOp(.2)
    op.extend_state(state, context)
    ext = state.get_extension('nh_thermostat')
    for name in ('eta', 'p_eta', 'Q'):
        value = getattr(ext, name)
        if layout == 'float32':
            value = value.astype(cp.float32)
        else:
            storage = cp.empty(value.size*2)
            storage[::2] = value
            value = storage[::2]
        setattr(ext, name, value)
    with patch.object(_chain_kernels, 'chain_step', side_effect=AssertionError('unsafe raw dispatch')):
        op.apply(state, context, .001)
    assert bool(cp.isfinite(state.p).all())


@pytest.mark.parametrize('kind', ['atomic', 'barostat'])
@pytest.mark.parametrize('override', ['subclass', 'instance', 'class'])
def test_custom_chain_recurrence_is_not_bypassed(kind, override, monkeypatch):
    cls = NoseHooverChainThermostatOp if kind == 'atomic' else MTTKNPTBarostatOp
    helper = '_integrate_p_eta_j' if kind == 'atomic' else '_integrate_p_xi_j'
    original = getattr(cls, helper)
    calls = []
    def customized(self, *args):
        calls.append(1)
        return original(self, *args)
    if override == 'subclass':
        cls = type('CustomRecurrence', (cls,), {helper: customized})
    elif override == 'class':
        monkeypatch.setattr(cls, helper, customized)
    op = cls(.2) if kind == 'atomic' else cls(BarostatConfig.iso(.5))
    if override == 'instance':
        from types import MethodType
        setattr(op, helper, MethodType(customized, op))
    context = SimulationContext(target_temp=300., constraints=[],
        target_stress=TargetStress.constant({'x': 0., 'y': 0., 'z': 0.})).resolve(step=0, time=0.)
    state = make_state()
    op.extend_state(state, context)
    op.apply(state, context, .001)
    assert len(calls) == 2 * 3 * 3  # backward/forward, chain sites, fourth-order stages


@pytest.mark.parametrize('config,stress', [
    (BarostatConfig.iso(.05), {'x': 1., 'y': 1., 'z': 1.}),
    (BarostatConfig(('x',), 'none', .05), {'x': 1.}),
    (BarostatConfig(('x', 'y', 'z', 'xy'), 'none', .05),
     {'x': 1., 'y': 2., 'z': 3., 'xy': .1}),
])
def test_fused_npt_trajectory(config, stress):
    target = TargetStress.constant(stress, unit='GPa')
    fast = make_copper_simulation(target_stress=target, barostat=config)
    fast.run(40)
    from contextlib import ExitStack
    from pydyn.dynamics.ensembles import _linear_kernels, _drive_kernels, _work_kernels
    with ExitStack() as reference_paths:
        reference_paths.enter_context(patch.object(_chain_kernels, 'compatible', new=lambda *a: False))
        reference_paths.enter_context(patch.object(_linear_kernels, 'compatible', new=lambda *a, **kw: False))
        reference_paths.enter_context(patch.object(_linear_kernels, 'direct_evolve', new=lambda *a, **kw: None))
        reference_paths.enter_context(patch.object(_drive_kernels, 'update', new=lambda *a, **kw: False))
        reference_paths.enter_context(patch.object(_work_kernels, 'gradient', new=lambda *a, **kw: None))
        reference = make_copper_simulation(target_stress=target, barostat=config)
        reference.run(40)
    for field in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(fast.state, field), getattr(reference.state, field),
                                   rtol=1e-11, atol=1e-11)
    for descriptor, fields in [('nh_thermostat', ('eta', 'p_eta')),
                              ('mttk_barostat', ('xi', 'p_xi', 'box_p'))]:
        for field in fields:
            cp.testing.assert_allclose(getattr(fast.state.get_extension(descriptor), field),
                getattr(reference.state.get_extension(descriptor), field), rtol=1e-11, atol=1e-11)
