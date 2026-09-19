"""Batch output flags without weakening speculative/commit validation."""
from types import SimpleNamespace

import cupy as cp
import pytest
import torch

from pydyn.sampling.runtime import BiasRuntime, _check_finite_outputs
from pydyn.sampling.integrations.pydyn import PyGASForceModel
from tools._sampling_outputs_reference import serial_finite_outputs, uncached_set_results
from .models import make_bundle


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('bad', [None, 'cv', 'forces', 'extra'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
def test_finite_outputs_match_reference(device, bad, invalid):
    values = {'cv': torch.ones(2, device=device, dtype=torch.float64),
              'forces': torch.ones((7, 3), device=device, dtype=torch.float64),
              'extra': torch.empty(0, device=device, dtype=torch.int64)}
    if bad is not None:
        values[bad] = torch.tensor([invalid], device=device, dtype=torch.float64)
    if bad is None:
        _check_finite_outputs(values); serial_finite_outputs(values)
    else:
        for check in (_check_finite_outputs, serial_finite_outputs):
            with pytest.raises(ValueError, match=f'nonfinite bias output: {bad}'):
                check(values)


def test_mixed_devices_and_first_error_order():
    values = {'first': torch.tensor([float('nan')], device='cuda'),
              'second': torch.tensor([float('inf')], device='cpu')}
    with pytest.raises(ValueError, match='first'):
        _check_finite_outputs(values)
    values['first'].fill_(0)
    with pytest.raises(ValueError, match='second'):
        _check_finite_outputs(values)


def test_commit_rechecks_mutated_outputs(tmp_path):
    bundle, config, inputs = make_bundle(tmp_path, 'static')
    runtime = BiasRuntime(bundle.manifest, config, device='cuda')
    geometry = [inputs[k].cuda() for k in ('positions','cell','side_array')]
    evaluation = runtime.evaluate(*geometry)
    original = evaluation.values['forces'].clone()
    evaluation.values['forces'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='forces'):
        runtime.commit(evaluation)
    assert runtime.last_step == -1
    evaluation.values['forces'].copy_(original)
    runtime.commit(evaluation)
    assert runtime.last_step == 0


def test_virial_mapping_ownership_and_stream_change():
    owner, reference = SimpleNamespace(), SimpleNamespace()
    values = {'bias': torch.tensor(1., device='cuda', dtype=torch.float64),
              'forces': torch.ones((2,3), device='cuda', dtype=torch.float64),
              'virial': torch.arange(9, device='cuda', dtype=torch.float64)}
    original = values['virial'].clone()
    PyGASForceModel._set_results(owner, values)
    uncached_set_results(reference, values)
    cp.testing.assert_array_equal(owner.results['virial'], reference.results['virial'])
    saved = owner.results['virial'].copy()
    order = owner._virial_order
    PyGASForceModel._set_results(owner, values)
    assert owner._virial_order is order
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        PyGASForceModel._set_results(owner, values)
        _check_finite_outputs(values)
        torch.cuda.current_stream().synchronize()
    cp.testing.assert_array_equal(owner.results['virial'], saved)
    torch.testing.assert_close(values['virial'], original, rtol=0, atol=0)
    values['virial'].zero_()
    torch.cuda.synchronize()
    cp.testing.assert_array_equal(owner.results['virial'], saved)


def test_tensor_subclass_keeps_serial_validation():
    from unittest.mock import patch
    class CustomTensor(torch.Tensor):
        pass
    value = torch.ones(3, device='cuda').as_subclass(CustomTensor)
    with patch.object(torch, 'stack', side_effect=AssertionError('subclass must use serial checks')):
        _check_finite_outputs({'custom': value})


@pytest.mark.parametrize('kind', ['packed', 'large', 'strided', 'mixed_dtype'])
def test_bounded_checks_cover_every_element(kind):
    size = 131073 if kind == 'large' else 128
    value = torch.zeros(size, device='cuda', dtype=torch.float64)
    if kind == 'strided':
        value = value[::2]
    extra = torch.empty(0, device='cuda', dtype=torch.int64 if kind == 'mixed_dtype' else torch.float64)
    values = {'force': value, 'extra': extra}
    from contextlib import nullcontext
    from unittest.mock import patch
    guard = (nullcontext() if kind == 'packed' else
             patch.object(torch, 'cat', side_effect=AssertionError('packing must fall back')))
    with guard:
        _check_finite_outputs(values)
        value[-1] = float('nan')
        with pytest.raises(ValueError, match='force'):
            _check_finite_outputs(values)
