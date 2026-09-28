"""Independent ASE image/edge oracle for the single-GPU Verlet service."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from ase import Atoms
from ase.neighborlist import neighbor_list

from pydyn.state import State
from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList


def state_of(positions, cell=(12., 13., 14.), pbc=True):
    return State().from_atoms(Atoms("Ar" * len(positions), positions=positions, cell=cell, pbc=pbc))


def keys(i, j, s):
    return [(int(a), int(b), *map(int, image)) for a, b, image in zip(i, j, s)]


def oracle(state, cutoff):
    return neighbor_list("ijS", state.to_atoms(), cutoff, self_interaction=False)


def assert_oracle(nl, state, **kwargs):
    i, j, offset = nl.find_neighbor(state, **kwargs)
    shifts = cp.asnumpy(nl.last_image_shifts)
    found = keys(cp.asnumpy(i), cp.asnumpy(j), shifts)
    expected = keys(*oracle(state, kwargs.get("cutoff", nl.cutoff)))
    assert len(found) == len(set(found)), "duplicate atom/image edge"
    assert set(found) == set(expected)
    np.testing.assert_allclose(cp.asnumpy(offset), shifts @ cp.asnumpy(state.box), rtol=0, atol=1e-12)
    return i, j, offset


@pytest.mark.parametrize("pbc", [False, True, (True, False, True)])
@pytest.mark.parametrize("box", [np.diag([12.3, 13.7, 14.2]),
    [[12., 0., 0.], [10., 5., 0.], [-8., 2., 6.]],
    [[2., 0., 0.], [1.6, 1.7, 0.], [.9, .2, 2.1]]])
def test_independent_random_images_moving_and_deforming(box, pbc):
    rng = np.random.default_rng(20260910)
    box = np.asarray(box)
    state = state_of(rng.uniform(-3., 4., (17, 3)) @ box, box, pbc)
    nl = VerletCudaNeighborList(state.N, 1, 2.3, skin=.7)
    for k in range(10):
        assert_oracle(nl, state)
        state.r += cp.asarray(rng.normal(0., .015, state.r.shape))
        if k == 2:
            f = cp.asarray([[.995, .005, 0.], [0., 1.003, .002], [0., 0., .999]])
            state.r = state.r @ f
            state.box = state.box @ f
        if k == 4:
            state.r[0, 0] += .8
        if k == 6:
            state.r = (state.r @ cp.linalg.inv(state.box) % 1.) @ state.box
    assert nl.rebuild_count > 1
    assert nl.reuse_count > 0


def test_multiple_box_crossings_and_nonintegral_bin_counts():
    state = state_of([[.1, 1, 1], [1.2, 1, 1]], cell=(10.3, 10.3, 10.3))
    nl = VerletCudaNeighborList(2, 1, 1.5, skin=.3)
    for image in (0, 1, 17, -51, 1234):
        state.r[0, 0] = .1 + image * 10.3
        assert_oracle(nl, state)
        assert nl.last_edge_count == 2


def test_unchanged_box_is_not_downloaded_and_bad_geometry_cannot_reuse(monkeypatch):
    state = state_of([[.1, 1, 1], [1.2, 1, 1]])
    nl = VerletCudaNeighborList(2, 1, 1.5, skin=.3)
    nl.prepare_candidates(state)
    asnumpy = cp.asnumpy
    downloads = []
    def record(array, *args, **kwargs):
        downloads.append(array)
        return asnumpy(array, *args, **kwargs)
    monkeypatch.setattr(cp, 'asnumpy', record)
    state.r[1, 0] += .01
    nl.prepare_candidates(state)
    assert downloads == []
    state.box[0,0] += .001
    nl.prepare_candidates(state)
    assert len(downloads) == 1 and downloads[0] is state.box
    valid = state.r.copy()
    state.r[-1, -1] = cp.nan
    with pytest.raises(ValueError, match='finite'): nl.prepare_candidates(state)
    state.r = valid
    nl.prepare_candidates(state)
    state.box[-1, -1] = cp.inf
    with pytest.raises(ValueError, match='finite'): nl.prepare_candidates(state)


def test_self_images_and_half_list_reconstruct_full_list():
    state = state_of([[.3, .2, .1]], cell=(1.5, 1.6, 1.7))
    nl = VerletCudaNeighborList(1, 1, 2.2, skin=.4)
    i, j, _ = assert_oracle(nl, state, step=0)
    full = set(keys(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(nl.last_image_shifts)))
    i, j, _ = nl.find_neighbor(state, step=0, list_type="half")
    half = set(keys(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(nl.last_image_shifts)))
    reverse = {(j, i, -x, -y, -z) for i, j, x, y, z in half}
    assert half.isdisjoint(reverse)
    assert half | reverse == full
    assert nl.capacity > 1
    assert nl.rebuild_count == 1


def test_half_list_pairs_and_cutoff_views():
    state = state_of([[.1, .2, .3], [1., 1., 1.], [1.5, .1, .3]], cell=(2.5, 3., 3.))
    nl = VerletCudaNeighborList(3, 1, 2., skin=.7)
    i, j, _ = assert_oracle(nl, state, step=0)
    full = set(keys(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(nl.last_image_shifts)))
    i, j, _ = nl.find_neighbor(state, step=0, list_type="half")
    half = set(keys(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(nl.last_image_shifts)))
    reverse = {(j, i, -x, -y, -z) for i, j, x, y, z in half}
    assert half.isdisjoint(reverse)
    assert half | reverse == full
    assert_oracle(nl, state, step=0, cutoff=1.1)
    assert nl.rebuild_count == 1
    with pytest.raises(ValueError, match="master cutoff"):
        nl.find_neighbor(state, cutoff=2.1)


def test_two_atoms_closing_at_half_skin_and_strict_fp64_boundary():
    state = state_of([[0., 0., 0.], [3.5, 0., 0.]], pbc=False)
    nl = VerletCudaNeighborList(2, 1, 3., skin=.5)
    assert_oracle(nl, state)
    state.r[0, 0] = .25
    state.r[1, 0] = 3.25
    assert_oracle(nl, state)
    assert nl.rebuild_count == 2
    assert nl.last_edge_count == 0
    state.r[0, 0] = 0.
    for d, count in [(np.nextafter(3., 0.), 2), (3., 0), (np.nextafter(3., np.inf), 0)]:
        state.r[1, 0] = d
        assert_oracle(nl, state)
        assert nl.last_edge_count == count


def test_candidate_boundary_can_enter_cutoff_before_rebuild():
    state = state_of([[0., 0., 0.], [3.49, 0., 0.]], pbc=False)
    nl = VerletCudaNeighborList(2, 1, 3., skin=.5)
    assert_oracle(nl, state)
    state.r[0, 0] += .249
    state.r[1, 0] -= .249
    assert_oracle(nl, state)
    assert nl.rebuild_count == 1 and nl.last_edge_count == 2


@pytest.mark.parametrize("f", [np.diag([.98, 1., 1.]),
    [[1., .04, .03], [0., 1., .02], [0., 0., 1.]],
    [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
def test_safe_affine_cell_reuse_updates_offsets(f):
    state = state_of([[.1, .1, .1], [11.7, .2, .1]])
    nl = VerletCudaNeighborList(2, 1, 2., skin=.6, cell_policy="deformation")
    old = assert_oracle(nl, state)
    old_copy = [cp.asnumpy(a).copy() for a in old]
    state.r = state.r @ cp.asarray(f)
    state.box = state.box @ cp.asarray(f)
    assert_oracle(nl, state)
    assert nl.rebuild_count == 1
    for actual, expected in zip(old, old_copy):
        np.testing.assert_array_equal(cp.asnumpy(actual), expected)


def test_cell_collapse_and_nonaffine_motion_rebuild_before_missing_pair():
    state = state_of([[0., 0., 0.], [3.6, 0., 0.]], pbc=False)
    nl = VerletCudaNeighborList(2, 1, 3., skin=.5)
    assert_oracle(nl, state)
    state.r *= .8
    state.box *= .8
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "deformation" and nl.last_edge_count == 2
    state.r[1, 0] += .4
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "displacement"


def test_schedule_delay_check_and_safety_override():
    state = state_of([[0., 0., 0.], [3.6, 0., 0.]], pbc=False)
    nl = VerletCudaNeighborList(2, 1, 3., skin=.5, every=3, delay=6, check=False)
    for step in range(6):
        assert_oracle(nl, state, step=step)
    assert nl.rebuild_count == 1
    assert_oracle(nl, state, step=6)
    assert nl.last_rebuild_reason == "scheduled"
    state.r[1, 0] = 2.9
    assert_oracle(nl, state, step=7)
    assert nl.safety_rebuild_count == 1
    assert nl.last_edge_count == 2
    nl.invalidate("restart")
    assert_oracle(nl, state, step=7)
    assert nl.last_rebuild_reason == "restart"
    assert_oracle(nl, state, step=0)
    assert nl.last_rebuild_reason == "step_reset"


def test_check_yes_static_schedule_reuses_and_zero_skin_always_rebuilds():
    state = state_of([[0., 0., 0.], [1., 0., 0.]])
    for skin, count in [(0., 5), (.5, 1)]:
        nl = VerletCudaNeighborList(2, 1, 3., skin=skin, every=2)
        for k in range(5):
            assert_oracle(nl, state, step=k)
        assert nl.rebuild_count == count


def test_static_changes_growth_and_invalid_inputs():
    state = state_of([[0., 0., 0.], [1., 0., 0.]])
    nl = VerletCudaNeighborList(2, 1, 2., skin=.5, cell_policy="rebuild")
    assert_oracle(nl, state)
    state.box[0, 0] += .001
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "cell"
    state.atomic_number[0] = 6
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "species"
    state.pbc[1] = False
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "pbc"
    state = state_of([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    assert_oracle(nl, state)
    assert nl.last_rebuild_reason == "atom_count"
    assert nl.N == 3
    state.r[0, 0] = cp.nan
    with pytest.raises(ValueError, match="finite"):
        nl.find_neighbor(state)
    state.r[0, 0] = 0.
    state.box[0, 0] = -12.
    with pytest.raises(ValueError, match="right-handed"):
        nl.find_neighbor(state)


def test_nondefault_stream_and_empty_graph():
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        state = state_of([[0., 0., 0.], [5., 5., 5.]])
        nl = VerletCudaNeighborList(2, 1, .5, skin=.5)
        assert_oracle(nl, state)
        state.r[1] = state.r[0] + .1
        assert_oracle(nl, state)
    stream.synchronize()
    assert nl.last_edge_count == 2


def efv(state, result):
    """Smooth pair potential; independent of any ML inference backend."""
    i, j, offset = map(cp.asnumpy, result)
    r = cp.asnumpy(state.r)
    v = r[j] - r[i] + offset
    d = np.linalg.norm(v, axis=1)
    weight = (3. - d) ** 3
    edge_force = (-3 * (3. - d) ** 2 / d)[:, None] * v
    f = np.zeros_like(r)
    np.add.at(f, i, edge_force)
    return weight.sum() / 2, f, -np.einsum("ei,ej->ij", v, edge_force) / 2


def test_energy_force_full_virial_against_independent_images():
    rng = np.random.default_rng(812)
    box = np.array([[5., 0., 0.], [2., 4., 0.], [.5, .8, 4.5]])
    state = state_of(rng.uniform(0, 1, (12, 3)) @ box, box)
    nl = VerletCudaNeighborList(12, 1, 3., skin=.5)
    for k in range(15):
        found = assert_oracle(nl, state)
        a, b, shifts = oracle(state, 3.)
        exact = (cp.asarray(a), cp.asarray(b), cp.asarray(shifts) @ state.box)
        for actual, expected in zip(efv(state, found), efv(state, exact)):
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12)
        state.r += cp.asarray(rng.normal(0, .015, state.r.shape))
        f = cp.asarray([[.999, .002, 0.], [0., 1.001, 0.], [0., 0., 1.]])
        state.r = state.r @ f
        state.box = state.box @ f


@pytest.mark.parametrize("kwargs", [dict(every=0), dict(every=2, delay=3),
    dict(skin=-1), dict(skin=float("nan")), dict(cell_policy="ignored"),
    dict(list_type="invalid"), dict(check="yes"), dict(safety_check=1)])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        VerletCudaNeighborList(2, 1, 2., **kwargs)
