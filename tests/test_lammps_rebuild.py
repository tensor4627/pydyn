"""Corner-motion rebuilding with an independent edge/image oracle."""
from itertools import product

import cupy as cp
import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list

from pydyn import State
from pydyn.neighbors import SharedNeighborList, VerletCudaNeighborList
from pydyn.neighbors._lammps_rebuild import corner_motion
import pydyn.neighbors.verlet_cuda_neighbor as module


def state_of(positions, cell, pbc=True):
    return State().from_atoms(Atoms('Ar'*len(positions), positions=positions, cell=cell, pbc=pbc))


def assert_edges(nl, state):
    i, j, offset = nl.find_neighbor(state)
    shifts = cp.asnumpy(nl.last_image_shifts)
    actual = {(int(a), int(b), *map(int,s)) for a,b,s in zip(cp.asnumpy(i),cp.asnumpy(j),shifts)}
    a,b,s = neighbor_list('ijS', state.to_atoms(), nl.cutoff)
    expected = {(int(x),int(y),*map(int,z)) for x,y,z in zip(a,b,s)}
    assert actual == expected
    np.testing.assert_allclose(cp.asnumpy(offset), shifts @ cp.asnumpy(state.box), rtol=0, atol=1e-11)


def test_default_and_shared_policy_selection():
    state = state_of([[0,0,0],[1,0,0]], [20,20,20])
    assert VerletCudaNeighborList(2, 1, 2.).cell_policy == 'lammps'
    for policy in ('lammps','deformation','rebuild'):
        service = SharedNeighborList({'nep':2.}, cell_policy=policy)
        service.view('nep').find_candidate_csr(state)
        assert service._master.cell_policy == policy
    with pytest.raises(ValueError): SharedNeighborList({'nep':2.},cell_policy='bad')


@pytest.mark.parametrize('skew', [False, True])
def test_corner_rule_matches_independent_reference(skew):
    reference = np.diag([20.,25.,30.])
    delta = np.diag([.03,-.02,.01])
    if skew:
        reference[1,0] = 5.
        delta[1,0] = -.04; delta[2,1] = .05
    current = reference+delta
    if skew:
        lengths=sorted(np.linalg.norm(np.array(s)@current-np.array(s)@reference)
                       for s in product([0,1],repeat=3))
        expected=sum(lengths[-2:])
    else:
        expected=np.linalg.norm(current.sum(axis=0)-reference.sum(axis=0))
    assert corner_motion(reference,current) == pytest.approx(expected,abs=1e-14)


@pytest.mark.parametrize('skew', [False, True])
def test_large_cell_uses_corner_rule_without_affine_solver(skew, monkeypatch):
    box = np.diag([20.,21.,22.])
    if skew: box[1,0]=3.; box[2,1]=2.
    state=state_of(np.array([[.01,.1,.1],[.99,.1,.1],[.4,.4,.4]])@box,box)
    nl=VerletCudaNeighborList(3,1,2.,skin=.6)
    assert_edges(nl,state)
    def forbidden(*args): raise AssertionError('corner path called SVD/affine solver')
    monkeypatch.setattr(module,'smallest_stretch',forbidden)
    initial_r=state.r.copy()
    # The corner budget alone causes a rebuild: coordinates do not move.
    state.box[0,0] += .7
    assert_edges(nl,state)
    assert nl.rebuild_count==2 and nl.last_rebuild_reason=='deformation'
    cp.testing.assert_array_equal(state.r,initial_r)
    # Small subsequent strain reuses the candidate graph.
    state.box[1,1] += .001
    assert_edges(nl,state)
    assert nl.rebuild_count==2


def test_reference_winding_does_not_change_rebuild_decisions():
    box=np.diag([20.,21.,22.])
    wrapped=state_of([[.1,.2,.3],[19.7,.2,.3],[5.,6.,7.]],box)
    unwrapped=wrapped.copy()
    winding=cp.asarray([[17,-9,5],[-12,4,-3],[7,9,11]])
    unwrapped.r += winding@unwrapped.box
    lists=[VerletCudaNeighborList(3,1,2.,skin=.6) for _ in range(2)]
    for step in range(8):
        for nl,s in zip(lists,(wrapped,unwrapped)): assert_edges(nl,s)
        assert lists[0].rebuild_count==lists[1].rebuild_count
        wrapped.box *= .999
        wrapped.r *= .999
        wrapped.r[0,1] += .002
        unwrapped.box=wrapped.box.copy()
        unwrapped.r=wrapped.r + winding@wrapped.box
    # Whole-cell jumps are not reduced modulo the current box by the checker.
    unwrapped.r[0] += unwrapped.box[0]
    assert_edges(lists[1],unwrapped)
    assert lists[1].rebuild_count > lists[0].rebuild_count


@pytest.mark.parametrize('cell,pbc', [([3.,3.5,4.],True),([20.,21.,22.],[True,False,True])])
def test_small_and_mixed_cells_keep_affine_safety_bound(cell,pbc,monkeypatch):
    state=state_of([[.1,.2,.3],[1.2,.3,.4]],cell,pbc)
    nl=VerletCudaNeighborList(2,1,2.,skin=.6)
    assert_edges(nl,state)
    calls=[]
    original=module.smallest_stretch
    def record(*args): calls.append(1); return original(*args)
    monkeypatch.setattr(module,'smallest_stretch',record)
    state.box *= .999; state.r *= .999
    assert_edges(nl,state)
    assert len(calls)==1


@pytest.mark.parametrize('seed', [13, 91])
def test_random_strain_motion_and_images_against_ase(seed):
    rng=np.random.default_rng(seed)
    box=np.array([[20.,0,0],[7.,18.,0],[3.,4.,19.]])
    state=state_of(rng.uniform(-2,3,(30,3))@box,box)
    nl=VerletCudaNeighborList(state.N,1,3.,skin=.5)
    for step in range(16):
        assert_edges(nl,state)
        transform=np.eye(3)+rng.normal(0,.002,(3,3))
        state.r=state.r@cp.asarray(transform)
        state.box=state.box@cp.asarray(transform)
        state.r += cp.asarray(rng.normal(0,.012,state.r.shape))
        if step==8: state.r[0] += state.box[0]
    assert nl.rebuild_count>1 and nl.reuse_count>0
