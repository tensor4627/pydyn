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


def test_candidate_csr_is_stable_and_filtered_views_are_lazy():
    from ase import Atoms
    atoms = Atoms('Ga3', positions=[[0,0,0], [3.1,0,0], [10,0,0]], cell=[30,30,30], pbc=True)
    state = State().from_atoms(atoms)
    service = SharedNeighborList({'nep':3., 'other':4.}, skin=1.)
    view = service.view('nep')
    first = view.find_candidate_csr(state)
    assert service._all is None
    assert int(first[1][-1]) == 2  # the candidate crosses the physical cutoff later
    for distance in (3.1, 2.9, 3.05):
        state.r[1,0] = distance
        current = view.find_candidate_csr(state)
        assert all(a is b for a, b in zip(first[:3], current[:3]))
        assert service._all is None
        i, j, _ = view.find_neighbor(state)
        assert i.size == (2 if distance < 3. else 0)
    assert service.rebuild_count == 1
    service.invalidate('restart')
    next_csr = view.find_candidate_csr(state)
    assert next_csr[1] is not first[1]
    assert service.rebuild_count == 2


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


def test_checked_pairs_match_independent_images_and_invalidate():
    atoms = bulk('GaN', 'zincblende', a=4.5, cubic=True).repeat(3)
    box = atoms.cell.array.copy(); box[1, 0] = 1.2
    atoms.set_cell(box, scale_atoms=True)
    state = State().from_atoms(atoms)
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=64)
    service = SharedNeighborList({'a': request, 'same': request, 'nep': 5.})
    view = service.view('a')
    for step in range(3):
        state.r *= 1.002; state.box *= 1.002
        state.r[0] += state.box[0]
        pairs = view.find_minimum_pairs(state)
        current = atoms.copy()
        current.set_cell(cp.asnumpy(state.box)); current.positions[:] = cp.asnumpy(state.r)
        i, j, images = neighbor_list('ijS', current, 3.)
        expected = np.stack((i, j), axis=1)
        expected = expected[np.lexsort((j, i))]
        cp.testing.assert_array_equal(pairs, cp.asarray(expected))
        fractional = (current.positions[j]-current.positions[i]) @ np.linalg.inv(current.cell.array)
        np.testing.assert_array_equal(images, -np.rint(fractional))
        assert view.find_minimum_pairs(state) is pairs
        assert service.view('same').find_minimum_pairs(state) is pairs
        assert service.geometry_count == step+1
    state.box *= .3
    with pytest.raises(ValueError, match='heights'):
        view.find_minimum_pairs(state)


@pytest.mark.parametrize('failure', ['capacity', 'pbc', 'species', 'empty'])
def test_checked_pairs_contract_changes(failure):
    from ase import Atoms
    atoms = Atoms('Ga3', positions=[[0,0,0], [2,0,0], [0,2,0]], cell=[20,20,20], pbc=True)
    state = State().from_atoms(atoms)
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=2)
    service = SharedNeighborList({'pairs': request})
    view = service.view('pairs')
    first = view.find_minimum_pairs(state)
    if failure == 'capacity':
        narrow = SharedNeighborList({'pairs': NeighborRequest(3., image_mode='minimum', max_neighbors=1)})
        with pytest.raises(ValueError, match='capacity'):
            narrow.view('pairs').find_minimum_pairs(state)
    elif failure == 'pbc':
        state.pbc[0] = False
        with pytest.raises(ValueError, match='PBC'):
            view.find_minimum_pairs(state)
    elif failure == 'species':
        state.atomic_number[0] = 7
        assert view.find_minimum_pairs(state) is not first
    else:
        state.r *= 4
        assert view.find_minimum_pairs(state).shape == (0, 2)


def test_checked_pairs_reject_image_disagreement():
    from ase import Atoms
    state = State().from_atoms(Atoms('Ga2', positions=[[0,0,0],[2,0,0]], cell=[20,20,20], pbc=True))
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=16)
    view = SharedNeighborList({'pairs': request}).view('pairs')
    view.find_neighbor(state)
    # Inject an incorrect image into the internal packet before validation to
    # verify the fused guard, independently of the candidate builder.
    view.last_image_shifts[0, 0] += 1
    with pytest.raises(ValueError, match='images'):
        view.find_minimum_pairs(state)
