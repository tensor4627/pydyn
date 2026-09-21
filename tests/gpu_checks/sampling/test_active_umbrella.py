"""Real GPU comparisons for the checked active-prefix umbrella specialization."""
import pytest
import torch
from pydyn.sampling.masked import MaskedMeanDistanceUmbrella, native_umbrella_parameters


@pytest.mark.parametrize('center,stiffness',[(2.,.2),(0.,0.),(1.e45,1.)])
def test_active_prefix_matches_autograd(center,stiffness):
    module=pytest.importorskip('pydyn.dynamics._native_device')
    torch.manual_seed(47)
    pos=torch.randn((16,3),dtype=torch.float64,device='cuda')*5
    cell=torch.tensor([[12.,0.,0.],[2.,13.,0.],[-1.,1.,14.]],dtype=torch.float64,device='cuda')
    edges=torch.randint(0,16,(128,2),dtype=torch.int64,device='cuda')
    count=torch.zeros((),dtype=torch.int64,device='cuda')
    original=edges.clone();saved_pos=pos.clone()
    model=torch.jit.script(MaskedMeanDistanceUmbrella(center,stiffness)).cuda()
    runner=module.ActiveUmbrella(pos,cell,edges,count,center,stiffness)
    torch.testing.assert_close(pos,saved_pos,rtol=0,atol=0)
    for length in (0,1,7,128,3,0):
        count.fill_(length);edges.copy_(original)
        reference=model(dict(positions=pos,cell=cell,side_array=edges,
            pair_mask=torch.arange(128,device='cuda')<count,pair_count=count))
        # Illegal unused indices prove that padded edges are not evaluated.
        edges[length:]=-999999
        actual=runner.evaluate()
        for name in ('cv_now','bias','forces','virial'):
            torch.testing.assert_close(actual[name],reference[name],rtol=0,atol=1e-12)
        frozen={k:v.clone() for k,v in actual.items()}
        pos.add_(.001);runner.evaluate()
        for k in actual:torch.testing.assert_close(actual[k],frozen[k],rtol=0,atol=0)


def test_active_prefix_stream_and_strain_derivatives():
    module=pytest.importorskip('pydyn.dynamics._native_device')
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        r=torch.tensor([[0.,0.,0.],[1.,.2,.1],[2.,.4,.1]],dtype=torch.float64,device='cuda')
        h=torch.tensor([[12.,0.,0.],[.2,13.,0.],[.1,.2,14.]],dtype=torch.float64,device='cuda')
        pairs=torch.tensor([[0,1],[1,0],[1,2],[2,1]],dtype=torch.int64,device='cuda')
        count=torch.tensor(4,dtype=torch.int64,device='cuda')
        runner=module.ActiveUmbrella(r,h,pairs,count,2.,.2)
        result=runner.evaluate();base_r=r.clone();base_h=h.clone();eps=1.e-5
        for a in range(3):
            r.copy_(base_r);r[1,a]+=eps;plus=runner.evaluate()['bias']
            r.copy_(base_r);r[1,a]-=eps;minus=runner.evaluate()['bias']
            torch.testing.assert_close(-(plus-minus)/(2*eps),result['forces'][1,a],rtol=0,atol=1e-10)
        order=[0,4,8,1,2,5,3,6,7]
        for a in range(3):
            for b in range(3):
                strain=torch.eye(3,dtype=torch.float64,device='cuda');strain[a,b]+=eps
                r.copy_(base_r@strain);h.copy_(base_h@strain);plus=runner.evaluate()['bias']
                strain[a,b]-=2*eps;r.copy_(base_r@strain);h.copy_(base_h@strain);minus=runner.evaluate()['bias']
                torch.testing.assert_close(-(plus-minus)/(2*eps),result['virial'][order.index(3*a+b)],rtol=0,atol=1e-10)
    stream.synchronize()


def test_specialization_checks_model_semantics(tmp_path):
    model=torch.jit.script(MaskedMeanDistanceUmbrella(2.,.2))
    path=tmp_path/'model.pt';torch.jit.save(model,str(path));loaded=torch.jit.load(str(path))
    assert native_umbrella_parameters(loaded)==(2.,.2)
    loaded.virial_order[0]=8
    assert native_umbrella_parameters(loaded) is None
    model.vectors.use_internal_dtype=True
    assert native_umbrella_parameters(model) is None
