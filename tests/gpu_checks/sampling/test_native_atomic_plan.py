"""Ordinary atomic lists use the same native program as NPT."""
import cupy as cp
import pytest
from .test_resident_execution import factory, compare


def ordinary(current, kind, sampling=True):
    from pydyn.dynamics.ensembles import verlet, nvt
    sim, bias, physical = current
    evaluator = sim.ensemble.force_evaluator
    if not sampling:
        evaluator = evaluator.base
        sim.hooks = []
    sim.ensemble = (verlet.VelocityVerlet(evaluator) if kind == 'nve' else
                    nvt.NVTNoseHoover(.1, evaluator) if kind == 'nhc' else
                    nvt.NVTBerendsen(.1, evaluator))
    return current


@pytest.mark.parametrize('kind', ['nve', 'nhc', 'berendsen'])
@pytest.mark.parametrize('sampling', [False, True])
@pytest.mark.parametrize('ramp', [False, True])
def test_atomic_native_trajectory(factory, kind, sampling, ramp):
    a, b = [ordinary(factory(ramp=ramp), kind, sampling) for _ in range(2)]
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
    if sampling:
        compare(a, b)
    else:
        for key in ('r', 'p', 'box'):
            cp.testing.assert_allclose(getattr(a[0].state, key), getattr(b[0].state, key), rtol=0, atol=1e-10)
    assert b[2].evaluation_count > 0


@pytest.mark.parametrize('kind',['nve','nhc','berendsen'])
def test_atomic_checkpoint_and_rebinding(factory,tmp_path,kind):
    from pydyn.sampling import save_checkpoint, load_checkpoint
    a,b = [ordinary(factory(),kind) for _ in range(2)]
    b[0].prepare(backend='device')
    a[0].run(2);b[0].run(2)
    path = save_checkpoint(b[0],b[1],tmp_path/'atomic.json',physical_id='atomic-fixture')
    c = ordinary(factory(),kind)
    load_checkpoint(c[0],c[1],path,physical_id='atomic-fixture')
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
    sim,_,_=ordinary(factory(),'nve',sampling=False)
    sim.state.pbc[2]=False
    report=sim.prepare(backend='device')
    assert sim._execution_plan.resident_execution is None
    assert report['execution_type']!='resident'


def test_native_partial_failure_notifies_sampling_hook_once(factory):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store
    from pydyn.dynamics.compiler.ir import literal
    sim, bias, _ = ordinary(factory(), 'nve')
    calls = []
    original_error = bias.on_error
    def on_error(driver, error):
        calls.append((driver.step_count, error))
        original_error(driver, error)
    bias.on_error = on_error
    overflow = PointwiseOp(PointwiseProgram((Store('r', literal(1e308) * literal(1e308)),)))
    sim.ensemble.op_list.insert(-1, (overflow, 1.))
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    with pytest.raises(ValueError, match='Geometry must be finite'):
        sim.run(1)
    assert sim._failed and sim.step_count == 0 and sim.time == 0.
    assert len(calls) == 1 and calls[0][0] == 0
    with pytest.raises(RuntimeError, match='fresh checkpoint'):
        sim.prepare(backend='device')
