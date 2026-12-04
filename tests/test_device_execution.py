from types import SimpleNamespace
import cupy as cp
import pytest
from tests.test_native_chains import native, chain, clone, simulation
from pydyn.dynamics._device_execution import ResidentThermostatGraph
from pydyn.dynamics.ensembles.nhc import FOURTH_ORDER_COEFFS
from pydyn.constants import Constants


def require_verified_pressure_capture():
    from cupyx import geterr
    from pydyn.dynamics.ensembles import _work_kernels
    if cp.__version__ != '13.6.0' or not _work_kernels._KNOWN_LU or geterr()['linalg'] != 'ignore':
        pytest.skip('Pressure graph capture requires the verified CuPy 13.6 FP64 LU interface')


@pytest.mark.parametrize('atoms', [3, 259])
@pytest.mark.parametrize('loops', [1, 2])
def test_graph_matches_native_with_live_parameters(native, atoms, loops):
    times = [c*.0005/loops for _ in range(loops) for c in FOURTH_ORDER_COEFFS]
    reference = native.ChainExecutor(atoms, 3, times)
    state = SimpleNamespace(N=atoms, p=cp.arange(atoms*3,dtype=cp.float64).reshape(atoms,3)*.01, m=cp.ones(atoms)*10)
    c = chain(3)
    graph = ResidentThermostatGraph(native, state, c, 3, times)
    old, old_c = clone(state), clone(c)
    for temp in (.026, .030, .019):
        cp.get_default_memory_pool().free_all_blocks()
        trash = cp.zeros((100000,), dtype=cp.float64)
        with cp.cuda.Stream(non_blocking=True) as stream:
            cp.cuda.Stream.null.synchronize()
            alias = state.p
            assert graph.thermostat(state,c,3.*atoms-1,temp,Constants.mv2_to_e)
            assert reference.thermostat(old,old_c,3.*atoms-1,temp,Constants.mv2_to_e)
            assert state.p is alias
            cp.testing.assert_array_equal(state.p,old.p)
            for name in ('eta','p_eta','Q'):
                cp.testing.assert_array_equal(getattr(c,name),getattr(old_c,name))
            stream.synchronize()
    assert graph.call_count == 3
    before = state.p.copy()
    state.m = state.m.astype(cp.float32)
    with pytest.raises(RuntimeError, match="rebound"):
        graph.thermostat(state,c,3.*atoms,.026,1.)
    cp.testing.assert_array_equal(state.p,before)


def test_device_prepare_no_mutation_and_clear(native):
    require_verified_pressure_capture()
    sim = simulation();sim.initialize()
    before = sim.state.p.copy()
    c = sim.state.get_extension('nh_thermostat'); old = clone(c)
    report = sim.prepare(backend='device')
    assert report['backend'] == 'device' and report['execution_type'] == 'hybrid'
    assert {i for node in report['operator_compilation'] for i in node['operator_indices']} == set(range(len(sim.ensemble.op_list)))
    assert report['buffer_bytes'] > 0
    cp.testing.assert_array_equal(sim.state.p,before)
    for name in ('eta','p_eta','Q'):cp.testing.assert_array_equal(getattr(c,name),getattr(old,name))
    sim.run(2)
    executor=sim._execution_plan.hybrid_execution
    assert executor.program.instruction_dispatches==2*len(executor.graphs)
    assert sim.prepare(False)['backend']=='generic'
    assert sim._execution_plan is None
    with pytest.raises(ValueError,match='backend'):sim.prepare(backend='invalid')


def test_structure_invalidation_and_failure_lock(native):
    require_verified_pressure_capture()
    sim = simulation();sim.prepare(backend='device')
    sim.dt *= 2
    with pytest.raises(RuntimeError, match='prepare'):sim.run(1)
    sim.prepare(backend='device')
    sim.run(1)
    sim.state.p = sim.state.p.astype(cp.float32)
    with pytest.raises(RuntimeError, match='prepare'):sim.step()


def test_graph_failure_never_replays_reference(native, monkeypatch):
    require_verified_pressure_capture()
    sim = simulation();sim.prepare(backend='device')
    executor = sim._execution_plan.hybrid_execution
    original = executor.program
    calls=[]
    class BrokenProgram:
        def begin(self):
            original.begin()
        def resume(self, stream):
            calls.append(1)
            raise RuntimeError('injected graph failure')
        def fail(self):
            original.fail()
    executor.program=BrokenProgram()
    before=sim.state.p.copy()
    with pytest.raises(RuntimeError,match='injected'):sim.step()
    assert calls==[1]
    cp.testing.assert_array_equal(sim.state.p,before)
    assert sim._failed
    with pytest.raises(RuntimeError, match='fresh checkpoint'):
        sim.prepare(backend='device')


def test_completed_step_observer_failure_can_reprepare(native):
    require_verified_pressure_capture()
    sim = simulation()
    calls = []
    def observe(driver):
        calls.append(driver.step_count)
        if len(calls) == 1:
            raise RuntimeError('observer failed once')
    sim.attach(observe)
    sim.prepare(backend='device')
    with pytest.raises(RuntimeError, match='observer failed'):
        sim.step()
    assert not sim._failed and sim.step_count == 1
    sim.prepare(backend='device')
    sim.step()
    assert calls == [1, 2]


def test_resident_graph_async_clear(native):
    import gc
    state=SimpleNamespace(N=3,p=cp.ones((3,3)),m=cp.ones(3))
    c=chain(3)
    graph=ResidentThermostatGraph(native,state,c,3,[.001])
    with cp.cuda.Stream(non_blocking=True) as stream:
        cp.cuda.Stream.null.synchronize()
        assert graph.thermostat(state,c,9.,.026,Constants.mv2_to_e)
        del graph
        gc.collect()
        stream.synchronize()
    assert bool(cp.isfinite(state.p).all())


@pytest.mark.parametrize('opaque', [False, True])
def test_device_prepare_plain_ensemble(native, opaque):
    from tests.test_prepared_execution import make
    from pydyn.dynamics.ensembles.base import Operator, PositionOp
    class Kick(Operator):
        def apply(self, state, context, dt):
            state.p += 1.0
    sim = make([(Kick(), 1.0), (PositionOp(), 1.0)] if opaque else None)
    assert not hasattr(sim.ensemble, 'force_evaluator')
    before = sim.state.r.copy()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid'
    assert report['backend'] == 'device'
    cp.testing.assert_array_equal(sim.state.r, before)
    sim.run(2)
    cp.testing.assert_allclose(sim.state.r, 0.05 if opaque else 0.02)
    cp.testing.assert_allclose(sim.state.p, 3.0 if opaque else 1.0)
    assert sim.step_count == 2


def test_device_prepare_plain_ensemble_without_native(monkeypatch):
    from tests.test_prepared_execution import make
    from pydyn.dynamics import _native_execution
    monkeypatch.setattr(_native_execution, 'load_native', lambda: None)
    sim = make()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'fallback'
    assert report['fallbacks']
    sim.run(2)
    cp.testing.assert_allclose(sim.state.r, 0.02)
    assert sim.step_count == 2
