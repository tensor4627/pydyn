"""Shared candidate topology and cutoff/image contracts, independently checked."""
import cupy as cp
import numpy as np
import pytest
from ase.build import bulk
from ase.neighborlist import neighbor_list

from pydyn import State
from pydyn.neighbors import SharedNeighborList, NeighborRequest


@pytest.mark.parametrize("repeat,pbc", [(1, True), (3, [True,True,False])])
def test_shared_views_match_ase_and_refresh_once(repeat, pbc):
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat)
    atoms.pbc = pbc
    h = atoms.cell.array.copy(); h[1,0] += .3
    atoms.set_cell(h, scale_atoms=True)
    state = State().from_atoms(atoms)
    service = SharedNeighborList({"large":5., "small":3., "half":NeighborRequest(4., "half"), "same":3.})
    for step in range(3):
        if step:
            state.r *= 1.005; state.box *= 1.005
            state.r[0] += state.box[0]  # wrapping change must rebuild safely
        current = atoms.copy()
        current.set_cell(cp.asnumpy(state.box)); current.positions[:] = cp.asnumpy(state.r)
        for name, cutoff in (("small",3.), ("large",5.), ("half",4.), ("same",3.)):
            view = service.view(name)
            i,j,_ = view.find_neighbor(state)
            actual = set(zip(cp.asnumpy(i), cp.asnumpy(j), map(tuple,cp.asnumpy(view.last_image_shifts))))
            ai,aj,images = neighbor_list("ijS", current, cutoff)
            expected = {(int(a),int(b),tuple(s)) for a,b,s in zip(ai,aj,images)
                        if name!="half" or a<b or (a==b and tuple(s)> (0,0,0))}
            assert actual == expected
        assert service.geometry_count == step+1
        assert service.rebuild_count <= step+1
        assert service.view("small").find_neighbor(state)[0] is service.view("same").find_neighbor(state)[0]
    service.invalidate("restart")
    service.view("small").find_neighbor(state)
    assert service.geometry_count == 4


def test_invalid_requirements():
    for value in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError): SharedNeighborList({"bad":value})
    with pytest.raises(ValueError): SharedNeighborList({})
    with pytest.raises(ValueError): NeighborRequest(3., "unknown")


def test_binding_is_explicit_and_atomic():
    class Component:
        results = {}
        neighbor_list = None
        def neighbor_request(self):
            return NeighborRequest(3.)
    a, b = Component(), Component()
    with pytest.raises(TypeError):
        SharedNeighborList.bind({"a":a, "opaque":object()})
    assert a.neighbor_list is None
    with pytest.raises(ValueError):
        SharedNeighborList.bind({"a":a, "duplicate":a})
    b.results = {"forces":object()}
    with pytest.raises(ValueError):
        SharedNeighborList.bind({"a":a, "used":b})
    assert a.neighbor_list is None
    b.results = {}
    service = SharedNeighborList.bind({"a":a, "b":b})
    assert a.neighbor_list.service is b.neighbor_list.service is service


def test_csr_empty_rows_and_capacity_during_reuse():
    from ase import Atoms
    atoms = Atoms('Ga3', positions=[[0,0,0], [2.9,0,0], [10,0,0]], cell=[30,30,30], pbc=True)
    state = State().from_atoms(atoms)
    service = SharedNeighborList({'small':2.5, 'large':4.}, skin=1., initial_capacity=1)
    view = service.view('small')
    for distance in (2.9, 2.49, 2.51):
        state.r[1,0] = distance
        i,j,offsets = view.find_neighbor(state)
        cj, rows, co, capacity = view.find_csr(state)
        counts = cp.bincount(i, minlength=state.N)
        cp.testing.assert_array_equal(rows[1:]-rows[:-1], counts)
        assert int(rows[-1]) == i.size
        assert capacity >= max(1,int(counts.max()))
        cp.testing.assert_array_equal(cj,j)
        cp.testing.assert_array_equal(co,offsets)
    assert service.rebuild_count == 1
