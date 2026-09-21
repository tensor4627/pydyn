from types import SimpleNamespace
import cupy as cp
import pytest
from tests.test_native_chains import native, chain, clone, simulation
from pydyn.dynamics._device_execution import ThermostatGraph
from pydyn.dynamics.ensembles.nhc import FOURTH_ORDER_COEFFS
from pydyn.constants import Constants


@pytest.mark.parametrize('atoms', [3, 259])
@pytest.mark.parametrize('loops', [1, 2])
def test_graph_matches_native_with_live_parameters(native, atoms, loops):
    times = [c*.0005/loops for _ in range(loops) for c in FOURTH_ORDER_COEFFS]
    graph = ThermostatGraph(native, atoms, 3, times)
    reference = native.ChainExecutor(atoms, 3, times)
    state = SimpleNamespace(N=atoms, p=cp.arange(atoms*3,dtype=cp.float64).reshape(atoms,3)*.01, m=cp.ones(atoms)*10)
    c = chain(3)
    old, old_c = clone(state), clone(c)
    for temp in (.026, .030, .019):
        cp.get_default_memory_pool().free_all_blocks()
        trash = cp.zeros((100000,), dtype=cp.float64)
        with cp.cuda.Stream(non_blocking=True) as stream:
            cp.cuda.Stream.null.synchronize()
            state.p = state.p.copy()  # Graph must not bind a public array address.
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
    assert not graph.thermostat(state,c,3.*atoms,.026,1.)
    cp.testing.assert_array_equal(state.p,before)


def test_device_prepare_no_mutation_and_clear(native):
    sim = simulation();sim.initialize()
    before = sim.state.p.copy()
    c = sim.state.get_extension('nh_thermostat'); old = clone(c)
    report = sim.prepare(backend='device')
    assert report['backend'] == 'device' and len(report['captured']) == 2
    assert report['buffer_bytes'] > 0
    cp.testing.assert_array_equal(sim.state.p,before)
    for name in ('eta','p_eta','Q'):cp.testing.assert_array_equal(getattr(c,name),getattr(old,name))
    sim.run(2)
    assert all(e.call_count==2 for e in sim._execution_plan.device_executors)
    assert sim.prepare(False)['backend']=='generic'
    assert sim._execution_plan is None
    with pytest.raises(ValueError,match='backend'):sim.prepare(backend='invalid')


def test_structure_invalidation_and_failure_lock(native):
    sim = simulation();sim.prepare(backend='device')
    sim.dt *= 2
    with pytest.raises(RuntimeError, match='prepare'):sim.run(1)
    sim.prepare(backend='device')
    sim.run(1)
    sim.state.p = sim.state.p.astype(cp.float32)
    with pytest.raises(RuntimeError, match='prepare'):sim.step()


def test_graph_failure_never_replays_reference(native, monkeypatch):
    sim = simulation();sim.prepare(backend='device')
    executor = sim._execution_plan.device_executors[0]
    calls=[]
    class BrokenGraph:
        def wait(self, **kwargs):
            pass
        def launch(self, **kwargs):
            calls.append(1)
            raise RuntimeError('injected graph failure')
    executor.graph=BrokenGraph()
    before=sim.state.p.copy()
    with pytest.raises(RuntimeError,match='injected'):sim.step()
    assert calls==[1]
    cp.testing.assert_array_equal(sim.state.p,before)


def test_alias_rejection_and_async_clear(native):
    import gc
    from pydyn.dynamics._device_execution import ThermostatGraph
    graph=ThermostatGraph(native,3,3,[.001])
    state=SimpleNamespace(N=3,p=cp.ones((3,3)),m=cp.ones(3))
    c=chain(3);c.p_eta=c.eta
    before=state.p.copy()
    assert not graph.thermostat(state,c,9.,.026,Constants.mv2_to_e)
    cp.testing.assert_array_equal(state.p,before)
    c=chain(3)
    with cp.cuda.Stream(non_blocking=True):
        cp.cuda.Stream.null.synchronize()
        assert graph.thermostat(state,c,9.,.026,Constants.mv2_to_e)
        del graph
        gc.collect()
    assert bool(cp.isfinite(state.p).all())
