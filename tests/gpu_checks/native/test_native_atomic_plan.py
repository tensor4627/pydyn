"""Ordinary atomic lists use the same native program as NPT."""
import cupy as cp
import pytest
from .test_resident_execution import factory, compare, restore_full_step


def ordinary(current, kind):
    from pydyn.dynamics.ensembles import verlet, nvt
    sim, _ = current
    evaluator = sim.ensemble.force_evaluator
    sim.ensemble = (verlet.VelocityVerlet(evaluator) if kind == 'nve' else
                    nvt.NVTNoseHoover(.1, evaluator) if kind == 'nhc' else
                    nvt.NVTBerendsen(.1, evaluator))
    return current


@pytest.mark.parametrize('kind', ['nve', 'nhc', 'berendsen'])
@pytest.mark.parametrize('ramp', [False, True])
def test_atomic_native_trajectory(factory, kind, ramp):
    a, b = [ordinary(factory(ramp=ramp), kind) for _ in range(2)]
    a[0].initialize(); b[0].initialize()
    before = b[0].state.copy()
    report = b[0].prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    assert b[0].state.get_extension('mttk_barostat') is None
    for key in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(before, key), getattr(b[0].state, key))
    def forbidden():
        raise AssertionError('Native atomic execution entered Python step')
    b[0].step = forbidden
    a[0].run(4); b[0].run(2); b[0].run(2)
    compare(a, b)
    assert b[1].evaluation_count > 0


@pytest.mark.parametrize('kind',['nve','nhc','berendsen'])
def test_atomic_checkpoint_and_rebinding(factory,kind):
    a,b = [ordinary(factory(),kind) for _ in range(2)]
    b[0].prepare(backend='device')
    a[0].run(2);b[0].run(2)
    c = ordinary(factory(),kind)
    restore_full_step(b[0], c[0])
    assert c[0]._execution_plan is None
    c[0].prepare(backend='device')
    for current in (a,b,c):
        current[0].state.p = current[0].state.p.copy()*.99
        current[0].state.m[0] *= 1.01
        current[0].run(2)
    compare(a,b);compare(b,c)
    b[0].prepare(False);a[0].run(1);b[0].run(1);compare(a,b)


def test_berendsen_zero_temperature_and_clipped_cooling(factory):
    for cold in (True,False):
        a,b = [ordinary(factory(),'berendsen') for _ in range(2)]
        for current in (a,b):
            if cold:current[0].state.p[:] = 0
            current[0].ensemble.op_list[0][0].t_tau = 1e-5
        b[0].prepare(backend='device')
        a[0].run(2);b[0].run(2);compare(a,b)


def test_native_atomic_reordered_list_and_nondefault_stream(factory):
    a,b = [ordinary(factory(),'nhc') for _ in range(2)]
    for current in (a,b):
        ops = current[0].ensemble.op_list
        drift = ops[2][0]
        ops[2:3] = [(drift,.4),(drift,.6)]
    a[0].run(3)  # The reference NEP API explicitly requires the default stream.
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        b[0].prepare(backend='device')
        b[0].run(3);compare(a,b)
    cp.cuda.get_current_stream().wait_event(stream.record())


def test_pressure_resources_follow_operators_not_ensemble_label(factory):
    from pydyn.dynamics.ensembles.verlet import VelocityVerlet
    current = factory();sim=current[0]
    sim.ensemble.op_list = VelocityVerlet(sim.ensemble.force_evaluator).op_list
    report=sim.prepare(backend='device')
    assert report['execution_type']=='resident',report
    assert sim.state.get_extension('mttk_barostat') is None
    assert not sim._execution_plan.resident_execution.drive_segments
    sim.run(1)


def test_partial_pbc_cannot_enter_native_neighbor_loop(factory):
    sim,_=ordinary(factory(),'nve')
    sim.state.pbc[2]=False
    report=sim.prepare(backend='device')
    assert sim._execution_plan.resident_execution is None
    assert report['execution_type']!='resident'
