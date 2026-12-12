import io
import pytest
import torch
from pygas.base.bias import MaskedMeanDistanceUmbrella
from examples.nep_sampling import MeanDistanceUmbrella
from pygas.runtime import BiasRuntime, SamplingConfig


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
