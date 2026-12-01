"""Python and in-memory script models in a real CUDA PyDyn integration loop."""
from unittest.mock import patch

import cupy as cp
import pytest
import torch

from pydyn.sampling import load_checkpoint, save_checkpoint
from .engine import make_sim, PHYSICAL_ID
from .models import MODES, PairCV, PairMetaD, PairOPES, PairUmbrella, fixture_config


def procedure(mode):
    if mode in ("metad", "wtmetad"):
        return PairMetaD(well_tempered=mode == "wtmetad")
    return {"static": PairUmbrella, "cvonly": PairCV, "opes": PairOPES}[mode]()


def compare(sim, bias, ref_sim, ref_bias, *, tolerance):
    assert sim.step_count == ref_sim.step_count == bias.runtime.last_step == ref_bias.runtime.last_step
    for key in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(sim.state, key), getattr(ref_sim.state, key),
                                   rtol=tolerance, atol=tolerance)
    for field in ("current", "state"):
        values = getattr(bias.runtime, field)
        refs = getattr(ref_bias.runtime, field)
        assert values.keys() == refs.keys()
        for key in values:
            torch.testing.assert_close(values[key], refs[key], rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("mode", MODES)
def test_object_backends_md_and_restart(mode, tmp_path):
    config = fixture_config(mode)
    eager = make_sim(procedure(mode), config, backend="eager")
    script = make_sim(procedure(mode), config, backend="torchscript")
    for sim, bias, _ in (eager, script):
        sim.run(4)
        assert bias.runtime.model_calls == 5
    assert eager[1].runtime.backend == "eager"
    assert script[1].runtime.backend == "torchscript"
    compare(*eager[:2], *script[:2], tolerance=1e-10)
    for sim, bias, _ in (eager, script):
        backend = bias.runtime.backend
        checkpoint = save_checkpoint(sim, bias, tmp_path / (backend + ".json"), physical_id=PHYSICAL_ID)
        resumed, other, _ = make_sim(procedure(mode), config, backend=backend)
        load_checkpoint(resumed, other, checkpoint, physical_id=PHYSICAL_ID)
        sim.run(4)
        resumed.run(4)
        compare(sim, bias, resumed, other, tolerance=0)
        resumed.finalize()
    compare(*eager[:2], *script[:2], tolerance=1e-10)
    eager[0].finalize()
    script[0].finalize()


def test_eager_md_never_requires_jit():
    def reject(*args, **kwargs):
        raise AssertionError("eager object evaluation accessed TorchScript")
    with patch.object(torch.jit, "script", reject), patch.object(torch.jit, "save", reject), \
            patch.object(torch.jit, "load", reject):
        sim, bias, _ = make_sim(PairUmbrella(), fixture_config("static"), backend="eager")
        sim.run(3)
        assert bias.runtime.model_calls == 4
        sim.finalize()
