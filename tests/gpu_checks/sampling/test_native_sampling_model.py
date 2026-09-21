"""Original pyGAS artifacts execute through LibTorch, without model recognition."""
import io
import pytest
import torch
from examples.nep_sampling import MeanDistanceUmbrella


@pytest.mark.parametrize('length', [0, 1, 7, 128])
def test_original_artifact_dynamic_pairs_and_owned_outputs(length):
    module = pytest.importorskip('pydyn.dynamics._native_device')
    torch.manual_seed(47)
    model = torch.jit.script(MeanDistanceUmbrella(2., .2)).cuda()
    artifact = io.BytesIO()
    torch.jit.save(model, artifact)
    runner = module.ScriptRunner(artifact.getvalue(), 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pos = torch.randn((16, 3), dtype=torch.float64, device='cuda')
        cell = torch.tensor([[12.,0.,0.],[2.,13.,0.],[-1.,1.,14.]], dtype=torch.float64, device='cuda')
        capacity = torch.randint(0, 16, (128, 2), device='cuda')
        capacity[length:] = -999999  # Unused padding must never reach the original model.
        pairs = capacity.narrow(0, 0, length)
        assert length == 0 or pairs.data_ptr() == capacity.data_ptr()
        values = dict(positions=pos, cell=cell, side_array=pairs,
                      cv_traj=torch.zeros((1,1),dtype=torch.float64,device='cuda'),
                      bias_traj=torch.zeros(1,dtype=torch.float64,device='cuda'),
                      saved_cv_nums=torch.zeros((),dtype=torch.int64,device='cuda'))
        result = runner.evaluate(values)
        reference = model(dict(values))
        for key in ('cv_now', 'bias', 'forces', 'virial'):
            torch.testing.assert_close(result[key], reference[key], rtol=0, atol=1e-12)
        frozen = {k:v.clone() for k,v in result.items()}
        pos.add_(.01)
        runner.evaluate(values)
        for key in result:
            torch.testing.assert_close(result[key], frozen[key], rtol=0, atol=0)
    stream.synchronize()
    assert runner.call_count == 2
