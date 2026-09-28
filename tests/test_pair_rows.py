"""Exact row compaction, warp boundaries and rejection before publication."""
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.neighbors import _pair_rows, shared


def packet(length, gaps=False):
    n=length+1
    r=cp.zeros((n,3),dtype=cp.float64)
    if length:r[1:,0]=cp.linspace(.1,2.,length)
    if gaps:r[1::2,0]=3.5
    h=cp.eye(3,dtype=cp.float64)*20
    src=cp.zeros(length,dtype=cp.int32)
    dst=cp.arange(1,n,dtype=cp.int32)
    images=cp.zeros((length,3),dtype=cp.int64)
    rows=cp.full(n+1,length,dtype=cp.int64);rows[0]=0
    return [r,h,cp.eye(3,dtype=cp.float64)/20,src,dst,images,rows,9.,max(1,length)]


def old(args):
    r,h,inv,src,dst,images,_,cutoff2,capacity=args
    r,h,inv,src,dst,images = map(cp.asnumpy, (r,h,inv,src,dst,images))
    pairs, counts, seen = [], {}, set()
    for center, destination, image in zip(src, dst, images):
        a,b,c = image
        offset = [(a*h[0,k] + b*h[1,k]) + c*h[2,k] for k in range(3)]
        delta = r[destination] - r[center]
        x,y,z = [delta[k] + offset[k] for k in range(3)]
        if (x*x + y*y) + z*z >= cutoff2:
            continue
        for k in range(3):
            fraction = (delta[0]*inv[0,k] + delta[1]*inv[1,k]) + delta[2]*inv[2,k]
            if image[k] != -np.rint(fraction):
                raise ValueError('invalid image')
        pair = int(center), int(destination)
        counts[pair[0]] = counts.get(pair[0], 0) + 1
        if pair in seen or counts[pair[0]] > capacity:
            raise ValueError('invalid pairs')
        seen.add(pair)
        pairs.append(pair)
    return cp.asarray(np.asarray(pairs, dtype=np.int64).reshape(-1, 2))


@pytest.mark.parametrize('length',[0,1,31,32,33,63,64,65,127])
@pytest.mark.parametrize('gaps',[False,True])
def test_exact_order_and_empty_rows(length,gaps):
    with cp.cuda.Stream(non_blocking=True) as stream:
        args=packet(length,gaps);before=[a.copy() for a in args[:7]]
        actual=_pair_rows.minimum_pairs(*args)
        cp.testing.assert_array_equal(actual,old(args))
        for a,b in zip(args[:7],before):cp.testing.assert_array_equal(a,b)
        saved=actual.copy();args[0][:]=0
        cp.testing.assert_array_equal(actual,saved)
        stream.synchronize()


@pytest.mark.parametrize('capacity',[31,32,33])
def test_capacity_counts_active_neighbors(capacity):
    args=packet(65,True);args[-1]=capacity  # 32 active among 65 candidates.
    if capacity<32:
        with pytest.raises(ValueError,match='capacity'):_pair_rows.minimum_pairs(*args)
    else:cp.testing.assert_array_equal(_pair_rows.minimum_pairs(*args),old(args))


@pytest.mark.parametrize('value',[np.nextafter(3.,0.),3.,np.nextafter(3.,np.inf)])
def test_strict_cutoff(value):
    args=packet(1);args[0][1,0]=value
    cp.testing.assert_array_equal(_pair_rows.minimum_pairs(*args),old(args))


def test_duplicate_across_warp_chunks_and_inactive_image():
    args=packet(65)
    args[4][30:33]=31
    args[5][30,0]=-1  # Inactive image precedes two identical active edges.
    with pytest.raises(ValueError):old(args)
    with pytest.raises(ValueError,match='duplicates'):_pair_rows.minimum_pairs(*args)
    args[4][30:33]=cp.arange(31,34,dtype=cp.int32);args[5][30,0]=0
    cp.testing.assert_array_equal(_pair_rows.minimum_pairs(*args),old(args))


def test_active_image_check_and_repair():
    args=packet(33);args[2]*=20
    with pytest.raises(ValueError):old(args)
    with pytest.raises(ValueError,match='images'):_pair_rows.minimum_pairs(*args)
    args[2]/=20
    cp.testing.assert_array_equal(_pair_rows.minimum_pairs(*args),old(args))


@pytest.mark.parametrize('kind',['tail','negative','center','destination'])
def test_malformed_owned_rows_fail_before_pack(kind):
    args=packet(33)
    if kind=='tail':args[6][-1]=32
    if kind=='negative':args[6][0]=-1
    if kind=='center':args[3][0]=1
    if kind=='destination':args[4][0]=-1
    with patch.object(_pair_rows,'_PACK',side_effect=AssertionError('bad packet published')):
        with pytest.raises(ValueError):_pair_rows.minimum_pairs(*args)


@pytest.mark.parametrize('kind',['missing_rows','row_dtype','strided_inverse','float32','capacity'])
def test_unsupported_storage_keeps_fallback(kind):
    args=packet(33)
    if kind=='missing_rows':args[6]=None
    if kind=='row_dtype':args[6]=args[6].astype(cp.int32)
    if kind=='strided_inverse':args[2]=cp.ones((3,6),dtype=cp.float64)[:,::2]
    if kind=='float32':args[0]=args[0].astype(cp.float32)
    if kind=='capacity':args[-1]=2**63
    with patch.object(_pair_rows,'_SELECT',side_effect=AssertionError('unsafe dispatch')):
        assert _pair_rows.minimum_pairs(*args) is None


@pytest.mark.parametrize('rows_available',[True,False])
def test_builtin_view_dispatch_and_cache(rows_available):
    from ase import Atoms
    from pydyn import State
    from pydyn.neighbors import SharedNeighborList,NeighborRequest
    from tools._pair_compaction_reference import mask_minimum_pairs
    state=State().from_atoms(Atoms('Ga3',positions=[[0,0,0],[2,0,0],[4,0,0]],cell=[20]*3,pbc=True))
    request=NeighborRequest(3.,image_mode='minimum',max_neighbors=4)
    service=SharedNeighborList({'large':5.,'sampling':request})
    view=service.view('sampling')
    expected=mask_minimum_pairs(view,state).copy();service._pairs.clear()
    if not rows_available:service._master._candidate_rows=None
    target=shared if rows_available else _pair_rows
    name='_pair_candidates' if rows_available else '_SELECT'
    with patch.object(target,name,side_effect=AssertionError('wrong compaction path')):
        actual=view.find_minimum_pairs(state)
    cp.testing.assert_array_equal(actual,expected)
    assert view.find_minimum_pairs(state) is actual
    assert service._all is None and not service._packets
