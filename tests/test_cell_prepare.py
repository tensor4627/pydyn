"""Fused preparation must preserve every old cell bin and periodic image."""
from itertools import product
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.neighbors import _cell_prepare as prepare
from pydyn.neighbors._cell_list import build_candidates
from tools._cell_prepare_reference import separate_build_candidates

PBC=list(product([False,True],repeat=3))


@pytest.mark.parametrize('pbc',PBC)
@pytest.mark.parametrize('n',[1,257])
def test_windings_exact_boundaries_and_stream(pbc,n):
    with cp.cuda.Stream(non_blocking=True) as stream:
        values=np.array([-2.,np.nextafter(-1.,0.),np.nextafter(1.,0.),1.,
                         2**39+.25,-2**39-.25,-0.,0.])
        fractional=cp.asarray(np.resize(values,(n,3)))
        original=fractional.copy();periodic=np.array(pbc,dtype=bool)
        expected=cp.where(cp.asarray(periodic),cp.floor(fractional),0).astype(cp.int64)
        cp.testing.assert_array_equal(prepare.windings(fractional,periodic),expected)
        cp.testing.assert_array_equal(fractional,original)
        stream.synchronize()


@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf,2.**40,-2.**40])
def test_invalid_fractional_then_repair(value):
    fractional=cp.zeros((257,3));fractional[-1,-1]=value
    for pbc in [np.ones(3,dtype=bool),np.zeros(3,dtype=bool)]:
        with pytest.raises(ValueError,match='Fractional coordinates'):
            prepare.windings(fractional,pbc)
    fractional[-1,-1]=np.nextafter(2.**40,0.)
    expected=cp.floor(fractional).astype(cp.int64)
    cp.testing.assert_array_equal(prepare.windings(fractional,np.ones(3,dtype=bool)),expected)


@pytest.mark.parametrize('bins',[(1,1,1),(7,11,13),(1024,1,1),(64,4,8)])
def test_bins_and_ids_exact(bins):
    rng=np.random.default_rng(987)
    with cp.cuda.Stream(non_blocking=True) as stream:
        bins=np.array(bins,dtype=np.int64);origin=np.array([-.125,.25,4.5])
        scale=np.array([7.,3.,11.])
        f=cp.asarray(rng.uniform(-2.,8.,(257,3)))
        f[0]=cp.asarray(origin+1/scale)
        f[1]=cp.asarray(np.nextafter(origin+1/scale,-np.inf))
        f[2]=cp.asarray(np.nextafter(origin+1/scale,np.inf))
        old=cp.floor((f-cp.asarray(origin))*cp.asarray(scale))
        old=cp.ascontiguousarray(cp.clip(old,0,cp.asarray(bins-1)),dtype=cp.int32)
        ids=old[:,0].astype(cp.int64)+bins[0]*(old[:,1].astype(cp.int64)+bins[1]*old[:,2])
        actual,actual_ids,counts=prepare.bin_atoms(f,origin,scale,bins)
        cp.testing.assert_array_equal(actual,old)
        cp.testing.assert_array_equal(actual_ids,ids)
        cp.testing.assert_array_equal(counts,cp.bincount(ids,minlength=int(np.prod(bins))))
        stream.synchronize()


@pytest.mark.parametrize('pbc',PBC)
@pytest.mark.parametrize('small',[False,True])
def test_full_graph_matches_separate_preparation(pbc,small):
    rng=np.random.default_rng(712)
    h=np.array([[3.,0.,0.],[.7,4.,0.],[-.4,.5,5.]])*(1 if small else 3)
    r=(rng.uniform(-2.,3.,(24,3)))@h
    periodic=np.array(pbc,dtype=bool)
    with cp.cuda.Stream(non_blocking=True) as stream:
        positions=cp.asarray(r);box=cp.asarray(h)
        expected=separate_build_candidates(positions,box,h,periodic,3.1)
        actual=build_candidates(positions,box,h,periodic,3.1)
        for k in [0,1,2,4]:cp.testing.assert_array_equal(actual[k],expected[k])
        assert actual[3]==expected[3]
        stream.synchronize()


def test_periodic_bounds_do_not_reduce_extrema():
    h=np.eye(3)*20
    old_min,old_max=cp.min,cp.max
    def checked_min(a,*args,**kwargs):
        assert a.ndim!=2, 'unused periodic minimum'
        return old_min(a,*args,**kwargs)
    def checked_max(a,*args,**kwargs):
        assert a.ndim!=2, 'unused periodic maximum'
        return old_max(a,*args,**kwargs)
    with patch.object(cp,'min',new=checked_min), patch.object(cp,'max',new=checked_max):
        result=build_candidates(cp.asarray([[0.,0.,0.],[2.,0.,0.]]),cp.asarray(h),h,
                                np.ones(3,dtype=bool),3.)
    assert len(result[0])==2


@pytest.mark.parametrize('layout',['float32','strided','large_bins'])
def test_unsupported_preparation_requests_fallback(layout):
    f=cp.ones((4,3));bins=np.array([2,2,2],dtype=np.int64)
    if layout=='float32':f=f.astype(cp.float32)
    if layout=='strided':f=cp.ones((4,6))[:,::2]
    if layout=='large_bins':bins=np.array([2**30,4,1],dtype=np.int64)
    assert prepare.bin_atoms(f,np.zeros(3),np.ones(3),bins) is None
    if layout!='large_bins':assert prepare.windings(f,np.ones(3,dtype=bool)) is None
