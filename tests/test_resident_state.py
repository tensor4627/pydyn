import cupy as cp
import pytest
from tests.test_native_chains import native, simulation


def test_owned_state_stable_across_steps(native):
    sim=simulation();sim.initialize();before=sim.state.copy()
    report=sim.prepare(backend='device')
    assert report['execution_type']=='hybrid'
    names=('r','p','m','box');arrays={n:getattr(sim.state,n) for n in names}
    for n in names:cp.testing.assert_array_equal(getattr(sim.state,n),getattr(before,n))
    sim.run(3)
    assert all(getattr(sim.state,n) is a for n,a in arrays.items())
    assert sim._execution_plan.resident_state.import_count==0
    saved=sim.state.copy();sim.run(1)
    assert not bool(cp.array_equal(saved.r,sim.state.r))
    assert saved.r.data.ptr!=sim.state.r.data.ptr
    replacement=sim.state.p.copy();replacement*=.99
    sim.state.p=replacement;sim.run(1)
    assert sim.state.p is arrays['p']
    assert sim._execution_plan.resident_state.import_count==1
    sim.prepare(False)
    assert sim.state.p is not arrays['p']


def test_species_change_requires_prepare(native):
    sim=simulation();sim.prepare(backend='device')
    sim.state.atomic_number[0]+=1
    with pytest.raises(RuntimeError,match='species'):sim.run(1)
