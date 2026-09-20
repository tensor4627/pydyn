import io
import cupy as cp
import pytest
import torch
from pydyn.sampling.masked import MaskedMeanDistanceUmbrella
from examples.nep_sampling import MeanDistanceUmbrella
from pydyn.sampling.runtime import BiasRuntime, SamplingConfig


@pytest.mark.parametrize('edges',[0,2,6])
def test_masked_model_and_native_script_match_legacy(edges):
    positions=torch.tensor([[0.,0.,0.],[1.,.2,.1],[2.,.4,.1]],dtype=torch.float64,device='cuda')
    cell=torch.tensor([[12.,0.,0.],[.2,13.,0.],[.1,.2,14.]],dtype=torch.float64,device='cuda')
    pairs=torch.tensor([[0,1],[1,0],[1,2],[2,1],[0,2],[2,0]],dtype=torch.int64,device='cuda')[:edges]
    cfg=SamplingConfig('static',(31,31,31),1,3.,4)
    old=BiasRuntime(MeanDistanceUmbrella(2.,.2),cfg)
    new=BiasRuntime(MaskedMeanDistanceUmbrella(2.,.2),cfg)
    padded=torch.zeros((12,2),dtype=torch.int64,device='cuda');padded[:edges]=pairs
    mask=torch.arange(12,device='cuda')<edges
    count=torch.tensor(edges,dtype=torch.int64,device='cuda')
    reference=old.evaluate(positions,cell,pairs).values
    got=new.evaluate_masked(positions,cell,padded,mask,count).values
    for k in reference:torch.testing.assert_close(got[k],reference[k],rtol=0,atol=1e-12)
    _native_device=pytest.importorskip('pydyn.dynamics._native_device')
    stream=io.BytesIO();torch.jit.save(new.runner.model,stream)
    runner=_native_device.ScriptRunner(stream.getvalue(),torch.cuda.current_device())
    values=dict(new.state,positions=positions,cell=cell,side_array=padded,pair_mask=mask,pair_count=count)
    actual=runner.evaluate(values)
    for k in reference:torch.testing.assert_close(actual[k],got[k],rtol=0,atol=1e-12)
    assert runner.call_count==1


def test_masked_neighbor_packet_matches_compact():
    from ase import Atoms
    from pydyn import State
    from pydyn.neighbors import SharedNeighborList, NeighborRequest
    state=State().from_atoms(Atoms('Ga3',positions=[[0,0,0],[1,0,0],[5,0,0]],cell=[12,12,12],pbc=True))
    service=SharedNeighborList({'bias':NeighborRequest(3.,image_mode='minimum',max_neighbors=4)},skin=.3)
    view=service.view('bias')
    for x in (5.,2.,7.):
        state.r[2,0]=x
        compact=view.find_minimum_pairs(state)
        pairs,mask,count=view.find_masked_pairs(state)
        assert pairs.shape==(12,2) and count.shape==()
        cp.testing.assert_array_equal(pairs[mask],compact)
        assert int(count)==len(compact)
        assert bool((pairs[~mask,0]==pairs[~mask,1]).all())
        assert bool(((pairs>=0)&(pairs<state.N)).all())


def test_native_neighbors_match_python_candidates():
    from ase.build import bulk
    from pydyn import State
    from pydyn.neighbors import SharedNeighborList, NeighborRequest
    _native_device=pytest.importorskip('pydyn.dynamics._native_device')
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet
    state=State().from_atoms(bulk('Cu','fcc',a=3.7,cubic=True)*(4,4,4))
    service=SharedNeighborList({'bias':NeighborRequest(3.,image_mode='minimum',max_neighbors=64),'physical':5.},skin=.3)
    kernels,owners=kernel_packet()
    native=_native_device.NativeNeighbors(torch.from_dlpack(state.r),torch.from_dlpack(state.box),5.,.3,3.,64,kernels)
    view=service.view('bias')
    for change in (0.,.01,.2,.01):
        state.r[0,0]+=change
        state.box *= 1.00001
        native.prepare();native.select()
        packet=view.find_masked_pairs(state)
        for a,b in zip(native.packet(),packet):
            cp.testing.assert_array_equal(cp.from_dlpack(a),b)
        candidates=native.candidates()
        master=service._master
        for a,b in zip(candidates,(master._idx_i,master._idx_j,master._images,master._candidate_rows)):
            cp.testing.assert_array_equal(cp.from_dlpack(a),b)
        assert native.rebuild_count==master.rebuild_count


def test_native_neighbor_empty_overflow_and_repair():
    _native_device=pytest.importorskip('pydyn.dynamics._native_device')
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet
    r=cp.asarray([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
    h=cp.eye(3)*20
    kernels,owners=kernel_packet()
    native=_native_device.NativeNeighbors(torch.from_dlpack(r),torch.from_dlpack(h),5.,.3,3.,1,kernels)
    native.prepare()
    with pytest.raises(ValueError,match='capacity'):native.select()
    r[:]=cp.asarray([[0.,0.,0.],[7.,0.,0.],[14.,0.,0.]])
    native.prepare();native.select()
    assert native.packet()[2].item()==0
    r[0,0]=cp.nan
    with pytest.raises(ValueError,match='finite'):native.prepare()
    r[0,0]=0.;h[0,0]=-20.
    with pytest.raises(ValueError,match='right-handed'):native.prepare()
    h[0,0]=20.
    native.prepare();native.select()
    assert native.packet()[2].item()==0


def test_masked_coordinate_and_strain_derivatives():
    pos=torch.tensor([[0.,0.,0.],[1.2,.3,.2],[2.,.5,.4]],device='cuda',dtype=torch.float64)
    cell=torch.tensor([[12.,0.,0.],[.2,13.,0.],[.1,.3,14.]],device='cuda',dtype=torch.float64)
    cfg=SamplingConfig('static',(31,31,31),1,3.,4)
    runtime=BiasRuntime(MaskedMeanDistanceUmbrella(2.,.2),cfg)
    pairs=torch.zeros((12,2),device='cuda',dtype=torch.int64)
    pairs[:6]=torch.tensor([[0,1],[0,2],[1,0],[1,2],[2,0],[2,1]],device='cuda')
    count=torch.tensor(6,device='cuda',dtype=torch.int64)
    mask=torch.arange(12,device='cuda')<count
    def evaluate(p,h):return runtime.evaluate_masked(p,h,pairs,mask,count).values
    values=evaluate(pos,cell);eps=1e-5
    for axis in range(3):
        plus=pos.clone();minus=pos.clone();plus[1,axis]+=eps;minus[1,axis]-=eps
        numerical=-(evaluate(plus,cell)['bias']-evaluate(minus,cell)['bias'])/(2*eps)
        torch.testing.assert_close(numerical,values['forces'][1,axis],rtol=0,atol=1e-10)
    virial=values['virial'][torch.tensor([0,3,4,6,1,5,7,8,2],device='cuda')].reshape(3,3)
    for row in range(3):
        for col in range(3):
            plus=torch.eye(3,device='cuda',dtype=torch.float64);minus=plus.clone()
            plus[row,col]+=eps;minus[row,col]-=eps
            numerical=-(evaluate(pos@plus,cell@plus)['bias']-evaluate(pos@minus,cell@minus)['bias'])/(2*eps)
            torch.testing.assert_close(numerical,virial[row,col],rtol=0,atol=1e-10)


@pytest.mark.parametrize('policy,code',[('lammps',0),('deformation',1),('rebuild',2)])
def test_native_small_master_images_and_rebuild_policies(policy,code):
    from ase import Atoms
    from pydyn import State
    from pydyn.neighbors import SharedNeighborList,NeighborRequest
    _native_device=pytest.importorskip('pydyn.dynamics._native_device')
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet
    state=State().from_atoms(Atoms('Ga2',positions=[[0,0,0],[3.1,.1,0]],cell=[7,7,7],pbc=True))
    service=SharedNeighborList({'bias':NeighborRequest(3.2,image_mode='minimum',max_neighbors=4),'nep':5.},skin=.3,cell_policy=policy)
    kernels,owners=kernel_packet()
    native=_native_device.NativeNeighbors(torch.from_dlpack(state.r),torch.from_dlpack(state.box),5.,.3,3.2,4,kernels)
    native.set_policy(code)
    for scale in (1.,.999,1.001,1.02):
        state.box*=scale;state.r[0,0]+=.01
        native.prepare();native.select()
        for a,b in zip(native.packet(),service.view('bias').find_masked_pairs(state)):
            cp.testing.assert_array_equal(cp.from_dlpack(a),b)
        master=service._master
        for a,b in zip(native.candidates(),(master._idx_i,master._idx_j,master._images,master._candidate_rows)):
            cp.testing.assert_array_equal(cp.from_dlpack(a),b)
        assert native.rebuild_count==master.rebuild_count
