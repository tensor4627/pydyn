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


@pytest.mark.parametrize('replacement', [False, True])
def test_equal_geometry_hit_does_not_borrow_mutated_old_arrays(replacement):
    from ase import Atoms
    atoms = Atoms('Cu2', positions=[[0, 0, 0], [7, 0, 0]], cell=[8, 8, 8], pbc=True)
    first = State().from_atoms(atoms)
    current = first.copy()
    view = SharedNeighborList({'nep': 2.}, skin=.3).view('nep')
    view.find_candidate_csr(first)
    old_r, old_h = first.r, first.box
    if replacement:
        first.r, first.box = current.r, current.box
        current = first
    old_r[0, 0] += .25
    old_h *= 1.1
    _, _, images, _, cell = view.find_candidate_csr(current)
    cp.testing.assert_array_equal(images @ cell, images @ current.box)
    i, j, offsets = view.find_neighbor(current)
    expected_i, expected_j, expected_s = neighbor_list('ijS', atoms, 2.)
    expected = {(int(a), int(b), tuple(s @ atoms.cell.array))
                for a, b, s in zip(expected_i, expected_j, expected_s)}
    actual = set(zip(cp.asnumpy(i), cp.asnumpy(j), map(tuple, cp.asnumpy(offsets))))
    assert actual == expected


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
        # Independent CPU reference also handles empty inputs on older CuPy.
        counts = cp.asarray(np.bincount(cp.asnumpy(i), minlength=state.N))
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
    state = State().from_atoms(Atoms('Ga2', positions=[[0,0,0],[22,0,0]], cell=[20,20,20], pbc=True))
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=16)
    service = SharedNeighborList({'pairs': request})
    view = service.view('pairs')
    expected = view.find_minimum_pairs(state).copy()
    service._pairs.clear()
    # Corrupt the cached inverse, leaving valid active periodic-image edges.
    # The guard must reject, not silently discard, those non-MIC edges.
    inverse = service._pair_cells[request][1]
    saved = inverse.copy()
    inverse.fill(0)
    with pytest.raises(ValueError, match='images'):
        view.find_minimum_pairs(state)
    assert request not in service._pairs
    inverse[:] = saved
    cp.testing.assert_array_equal(view.find_minimum_pairs(state), expected)


def test_direct_pairs_are_lazy_and_match_frozen_reference(monkeypatch):
    from tools._sampling_pairs_reference import filtered_minimum_pairs
    atoms = bulk('GaN', 'zincblende', a=4.5, cubic=True).repeat(3)
    atoms.cell[1, 0] = .8
    state = State().from_atoms(atoms)
    requests = {'small': NeighborRequest(3., image_mode='minimum', max_neighbors=64),
                'wide': NeighborRequest(4., image_mode='minimum', max_neighbors=128), 'physical': 5.}
    direct, reference = SharedNeighborList(requests), SharedNeighborList(requests)
    for step in range(4):
        if step:
            state.r *= 1.002; state.box *= 1.002
            state.r[0, 0] += .01
        for name in ('small', 'wide'):
            pairs = direct.view(name).find_minimum_pairs(state)
            cp.testing.assert_array_equal(pairs, filtered_minimum_pairs(reference.view(name), state))
        assert direct._all is None and not direct._packets and not direct._csr
    # Requesting another consumer's view afterwards must still work.
    for actual, expected in zip(direct.view('physical').find_neighbor(state),
                                reference.view('physical').find_neighbor(state)):
        cp.testing.assert_array_equal(actual, expected)
    def no_filter(*args, **kwargs):
        raise AssertionError('pairs materialized a filtered neighbor view')
    monkeypatch.setattr(direct._master, '_filter_candidates', no_filter)
    state.r[0, 0] += .01
    direct.view('small').find_minimum_pairs(state)
    assert direct._all is None


@pytest.mark.parametrize('distance', [np.nextafter(3., 0.), 3., np.nextafter(3., np.inf)])
def test_direct_pairs_cutoff_boundary_and_candidate_capacity(distance):
    from ase import Atoms
    from tools._sampling_pairs_reference import filtered_minimum_pairs
    atoms = Atoms('Ga4', positions=[[0,0,0],[distance,0,0],[0,4,0],[10,10,10]], cell=[30]*3, pbc=True)
    state = State().from_atoms(atoms)
    requests = {'pairs': NeighborRequest(3., image_mode='minimum', max_neighbors=1), 'large': 6.}
    direct, old = SharedNeighborList(requests, skin=1.), SharedNeighborList(requests, skin=1.)
    pairs = direct.view('pairs').find_minimum_pairs(state)
    cp.testing.assert_array_equal(pairs, filtered_minimum_pairs(old.view('pairs'), state))
    assert pairs.shape == (2 if distance < 3. else 0, 2)
    assert direct._master.candidate_max_neighbors > 1


def test_direct_pairs_cutoff_crossing_without_rebuild_and_empty_graph():
    from ase import Atoms
    atoms = Atoms('Ga3', positions=[[0,0,0],[3.1,0,0],[10,10,10]], cell=[30]*3, pbc=True)
    state = State().from_atoms(atoms)
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=1)
    service = SharedNeighborList({'pairs': request}, skin=1.)
    view = service.view('pairs')
    for distance in (3.1, 2.9, 3.05):
        state.r[1, 0] = distance
        pairs = view.find_minimum_pairs(state)
        assert pairs.shape == (2 if distance < 3. else 0, 2)
    assert service.rebuild_count == 1
    state.r[1, 0] = 8.
    assert view.find_minimum_pairs(state).shape == (0, 2)
    assert service._master.candidate_edge_count == 0
    assert service.rebuild_count == 2


def test_direct_pairs_reject_duplicate_active_images_without_caching():
    from ase import Atoms
    state = State().from_atoms(Atoms('Ga2', positions=[[0,0,0],[2,0,0]], cell=[20]*3, pbc=True))
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=8)
    service = SharedNeighborList({'pairs': request})
    service._prepare(state)
    master = service._master
    original = master._idx_i, master._idx_j, master._images
    master._idx_i, master._idx_j, master._images = (cp.repeat(x, 2, axis=0) for x in original)
    with pytest.raises(ValueError, match='duplicates'):
        service.view('pairs').find_minimum_pairs(state)
    assert request not in service._pairs
    master._idx_i, master._idx_j, master._images = original
    assert service.view('pairs').find_minimum_pairs(state).shape == (2, 2)


@pytest.mark.parametrize('failure', ['left_handed', 'nan', 'mixed_pbc', 'small_cell'])
def test_direct_pairs_invalid_geometry_then_repair(failure):
    from ase import Atoms
    state = State().from_atoms(Atoms('Ga2', positions=[[0,0,0],[2,0,0]], cell=[20]*3, pbc=True))
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=8)
    service = SharedNeighborList({'pairs': request})
    expected = service.view('pairs').find_minimum_pairs(state).copy()
    if failure == 'left_handed': state.box[0,0] = -20.
    elif failure == 'nan': state.r[0,0] = cp.nan
    elif failure == 'mixed_pbc': state.pbc[0] = False
    else: state.box *= .25
    with pytest.raises(ValueError): service.view('pairs').find_minimum_pairs(state)
    assert request not in service._pairs
    state.box[:] = cp.eye(3) * 20.
    state.r[0,0] = 0.
    state.pbc[:] = True
    cp.testing.assert_array_equal(service.view('pairs').find_minimum_pairs(state), expected)


def test_active_capacity_crossing_fails_and_recovers_without_rebuild():
    from ase import Atoms
    state = State().from_atoms(Atoms('Ga3', positions=[[0,0,0],[2.9,0,0],[-3.1,0,0]],
                                    cell=[30]*3, pbc=True))
    request = NeighborRequest(3., image_mode='minimum', max_neighbors=1)
    service = SharedNeighborList({'pairs': request, 'larger': 5.}, skin=1.)
    view = service.view('pairs')
    expected = view.find_minimum_pairs(state).copy()
    assert service._master.candidate_max_neighbors > request.max_neighbors
    state.r[2, 0] = -2.9
    with pytest.raises(ValueError, match='capacity'):
        view.find_minimum_pairs(state)
    assert request not in service._pairs
    state.r[2, 0] = -3.1
    cp.testing.assert_array_equal(view.find_minimum_pairs(state), expected)
    assert service.rebuild_count == 1
