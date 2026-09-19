"""Bounded capture preserves exact search order and every overflow edge."""
from itertools import product
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.neighbors import _cell_list as cells
from tools._cell_capture_reference import two_pass_build_candidates


def compare(r,h,pbc,radius):
    with cp.cuda.Stream(non_blocking=True) as stream:
        r=cp.asarray(r);box=cp.asarray(h);pbc=np.array(pbc,dtype=bool)
        expected=two_pass_build_candidates(r,box,h,pbc,radius)
        actual=cells.build_candidates(r,box,h,pbc,radius)
        for k in (0,1,2,4):cp.testing.assert_array_equal(actual[k],expected[k])
        assert actual[3]==expected[3]
        stream.synchronize()
    return actual


@pytest.mark.parametrize('pbc',list(product([False,True],repeat=3)))
@pytest.mark.parametrize('length',[4.,12.])
def test_skew_unwrapped_images_and_overflow(pbc,length):
    rng=np.random.default_rng(2026)
    h=np.array([[length,0,0],[.7,length,0],[-.4,.5,length]])
    compare(rng.uniform(-2,3,(128,3))@h,h,pbc,3.1)


@pytest.mark.parametrize('cluster',[64,65,66,128])
def test_exact_capacity_and_mixed_overflow(cluster):
    rng=np.random.default_rng(8)
    r=rng.uniform(0,.2,(128,3));r[:cluster]+=5;r[cluster:]+=25
    calls={k:0 for k in ('_SEARCH','_CAPTURE','_OVERFLOW','_PACK_CAPTURE')}
    def wrapper(name,original):
        def call(*args):
            calls[name]+=1
            return original(*args)
        return call
    # Reference graph is outside these counters; production routing only.
    h=np.eye(3)*40;pbc=np.ones(3,dtype=bool)
    r=cp.asarray(r);box=cp.asarray(h)
    expected=two_pass_build_candidates(r,box,h,pbc,1.)
    from contextlib import ExitStack
    with ExitStack() as stack:
        for name in calls:stack.enter_context(patch.object(cells,name,new=wrapper(name,getattr(cells,name))))
        actual=cells.build_candidates(r,box,h,pbc,1.)
    for k in (0,1,2,4):cp.testing.assert_array_equal(actual[k],expected[k])
    assert actual[3]==max(cluster,128-cluster)-1
    assert calls==dict(_SEARCH=0,_CAPTURE=1,_OVERFLOW=int(cluster>65),_PACK_CAPTURE=1)


def test_empty_edges_and_cutoff_boundary():
    h=np.eye(3)*1024
    r=np.zeros((128,3));r[:,0]=np.arange(128)*4
    empty=compare(r,h,[True]*3,1.)
    assert empty[0].size==0 and empty[3]==0
    for x in [np.nextafter(1.,0.),1.,np.nextafter(1.,np.inf)]:
        r[1,0]=x
        compare(r,h,[True]*3,1.)


@pytest.mark.parametrize('n,expected',[(0,False),(127,False),(128,True),(65536,True),(65537,False)])
def test_capture_scratch_budget(n,expected):
    assert cells._capture_supported(n) is expected


def test_small_system_retains_two_pass():
    rng=np.random.default_rng(19);h=np.eye(3)*12
    with patch.object(cells,'_CAPTURE',side_effect=AssertionError('small-system capture')):
        compare(rng.uniform(0,12,(32,3)),h,[True]*3,3.)
