"""Grouped DLPack exports retain storage, producer ordering and fallback."""
import gc
from types import SimpleNamespace
import cupy as cp
import pytest
import torch
from pydyn.sampling.integrations._outputs import grouped_outputs
from pydyn.sampling.integrations.pydyn import PyGASForceModel
from tools._output_handoff_reference import individual_set_results

@pytest.mark.parametrize('mode',['same','torch_default','cupy_default','different'])
def test_stream_order_storage_lifetime_and_aliasing(mode):
    producer=torch.cuda.default_stream() if mode=='torch_default' else torch.cuda.Stream()
    consumer=(cp.cuda.ExternalStream(producer.cuda_stream) if mode=='same' else
              cp.cuda.Stream.null if mode=='cupy_default' else cp.cuda.Stream(non_blocking=True))
    with torch.cuda.stream(producer),consumer:
        torch.cuda._sleep(1000000)
        values={'bias':torch.tensor(2.,device='cuda',dtype=torch.float64),
                'forces':torch.arange(771,device='cuda',dtype=torch.float64).reshape(257,3),
                'virial':torch.arange(9,device='cuda',dtype=torch.float64)}
        actual=SimpleNamespace();reference=SimpleNamespace()
        PyGASForceModel._set_results(actual,values)
        individual_set_results(reference,values)
        assert cp.cuda.get_current_stream().ptr==consumer.ptr
        assert torch.cuda.current_stream().cuda_stream==producer.cuda_stream
        for key in actual.results:
            cp.testing.assert_array_equal(actual.results[key],reference.results[key])
        assert actual.results['forces'].data.ptr==values['forces'].data_ptr()
        assert actual.results['potential_energy'].data.ptr==values['bias'].data_ptr()
        assert actual.results['virial'].data.ptr!=values['virial'].data_ptr()
        values['forces'].fill_(7);values['virial'].zero_();producer.synchronize()
        cp.testing.assert_array_equal(actual.results['forces'],cp.full((257,3),7.))
        expected=cp.asarray([[0.,3.,4.],[6.,1.,5.],[7.,8.,2.]])
        cp.testing.assert_array_equal(actual.results['virial'],expected)
        del values,reference
        gc.collect()
        cp.testing.assert_array_equal(actual.results['virial'],expected)
        cp.testing.assert_array_equal(actual.results['forces'],cp.full((257,3),7.))

@pytest.mark.parametrize('kind',['float32','strided','negative','subclass','cpu'])
def test_unsupported_tensors_request_original_path(kind):
    t=torch.ones(8,device='cuda',dtype=torch.float64)
    if kind=='float32':t=t.float()
    if kind=='strided':t=t[::2]
    if kind=='negative':t=torch._neg_view(t)
    if kind=='subclass':
        class CustomTensor(torch.Tensor):pass
        t=t.as_subclass(CustomTensor)
    if kind=='cpu':t=t.cpu()
    assert grouped_outputs((t,)) is None


def test_detach_and_empty_view_offsets():
    base=torch.arange(12,device='cuda',dtype=torch.float64,requires_grad=True)
    values=(base[2:8],base[:0])
    actual=grouped_outputs(values)
    assert actual[0].data.ptr==values[0].data_ptr()
    cp.testing.assert_array_equal(actual[0],cp.arange(2,8,dtype=cp.float64))
    assert actual[1].shape==(0,)


def test_noncontiguous_force_fallback_matches_old():
    values={'bias':torch.ones((),device='cuda',dtype=torch.float64),
            'forces':torch.arange(18,device='cuda',dtype=torch.float64).reshape(3,6)[:,::2],
            'virial':torch.arange(9,device='cuda',dtype=torch.float64)}
    a,b=SimpleNamespace(),SimpleNamespace()
    PyGASForceModel._set_results(a,values);individual_set_results(b,values)
    for key in a.results:cp.testing.assert_array_equal(a.results[key],b.results[key])
