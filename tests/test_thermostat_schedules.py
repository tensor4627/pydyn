"""Thermostat masses retain the schedule reference at every creation boundary."""
import cupy as cp
import pytest
from pydyn import SimulationContext, TargetStress
from pydyn.state import CanonicalSpinExtension
from pydyn.schedules import LinearRamp
from pydyn.dynamics.ensembles.nhc import (
    NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp, MTTKNPTBarostatOp,
)
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from tests.test_chain_fusion import make_state


def setup(kind):
    state = make_state()
    if kind == 'spin':
        state.register_extension(CanonicalSpinExtension(
            spins=cp.asarray([[1., .2, .1], [.1, 1., .3]]),
            momenta=cp.full((2, 3), .01), inertias=cp.ones(2)))
        op = TSPINNoseHooverChainThermostatOp(.2)
        name = op.thermostat_descriptor
    elif kind == 'atomic':
        op, name = NoseHooverChainThermostatOp(.2), 'nh_thermostat'
    else:
        op, name = MTTKNPTBarostatOp(BarostatConfig.iso(.5)), 'mttk_barostat'
    context = SimulationContext(target_temp=LinearRamp(300., 600., 0., 1.), constraints=[],
        target_stress=TargetStress.constant({'x': 0., 'y': 0., 'z': 0.}))
    return state, op, name, context


@pytest.mark.parametrize('kind', ['atomic', 'spin', 'barostat'])
def test_initializing_mid_ramp_keeps_reference_masses(kind):
    initial, op, name, context = setup(kind)
    op.extend_state(initial, context.resolve(step=0, time=0.))
    middle, other, _, _ = setup(kind)
    other.extend_state(middle, context.resolve(step=50, time=.5))
    fields = ('W', 'R') if kind == 'barostat' else ('Q',)
    for field in fields:
        cp.testing.assert_array_equal(getattr(initial.get_extension(name), field),
                                      getattr(middle.get_extension(name), field))


@pytest.mark.parametrize('kind', ['atomic', 'spin'])
def test_temperature_ramp_reuses_chain_without_reset(kind):
    state, op, name, context = setup(kind)
    op.extend_state(state, context.resolve(step=0, time=0.))
    chain = state.get_extension(name)
    masses = chain.Q.copy()
    for step, time in enumerate((0., .25, .5, .75, 1.)):
        conditions = context.resolve(step=step, time=time)
        op.extend_state(state, conditions)
        op.apply(state, conditions, .0001)
        assert state.get_extension(name) is chain
        cp.testing.assert_array_equal(chain.Q, masses)
        assert bool(cp.isfinite(chain.p_eta).all())
