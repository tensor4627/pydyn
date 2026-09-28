from __future__ import annotations

import torch

from pydyn.sampling.base.artifact import OPES_INPUTS, OPES_OUTPUTS, _capture_opes_joint
from pydyn.sampling.upstream_tests.opes_models import CartesianOPES
from pydyn.sampling.upstream_tests.test_opes import config


def _inputs(model: CartesianOPES, state: dict[str, torch.Tensor], value: float, step: int):
    result = dict(state)
    result.update(
        {
            "positions": torch.tensor([[value, 0.0, 0.0]], dtype=torch.double),
            "cell": torch.eye(3, dtype=torch.double),
            "side_array": torch.empty((0, 2), dtype=torch.int64),
            "opes_step": torch.tensor(step, dtype=torch.int64),
        }
    )
    return result


def _state(output: dict[str, torch.Tensor]):
    return {name: output[name] for name in OPES_INPUTS[4:]}


def _assert_outputs(actual, expected):
    for name, observed in zip(OPES_OUTPUTS, actual):
        reference = expected[name]
        if reference.dtype.is_floating_point:
            torch.testing.assert_close(observed, reference, rtol=1.0e-10, atol=1.0e-10)
        else:
            assert torch.equal(observed, reference), name


def test_opes_joint_export_matches_deposition_merge_and_state_restart():
    model = CartesianOPES(
        config(pace=1, sigma=[0.3], compression_threshold=1.0, recursive_merge=True)
    ).double().eval()
    state = model.initialize_state(8)
    trace = _inputs(model, state, 3.10, 0)
    captured = _capture_opes_joint(
        model, tuple(trace[name] for name in OPES_INPUTS)
    )
    for step, value in enumerate((3.10, 3.10, -3.10, 0.0)):
        current = _inputs(model, state, value, step)
        expected = model(dict(current))
        actual = captured(*(current[name] for name in OPES_INPUTS))
        _assert_outputs(actual, expected)
        state = _state(expected)


def test_opes_joint_materializes_disconnected_cell_gradient_without_zero_link():
    class PositionOnlyOPES(CartesianOPES):
        def _cal_cv(self, pos, cell, side_array):
            del cell, side_array
            return pos[0, : self.cv_size]

    model = PositionOnlyOPES(config(pace=1)).double().eval()
    state = model.initialize_state(4)
    first = model(_inputs(model, state, 0.25, 0))
    deposited = model(_inputs(model, _state(first), 0.25, 1))
    current = _inputs(model, _state(deposited), 0.35, 2)
    captured = _capture_opes_joint(
        model, tuple(current[name] for name in OPES_INPUTS)
    )
    actual = dict(
        zip(OPES_OUTPUTS, captured(*(current[name] for name in OPES_INPUTS)))
    )
    assert torch.count_nonzero(actual["virial"]) == 0
    assert torch.count_nonzero(actual["forces"]) > 0


def test_opes_state_crosses_torchscript_and_ordered_export_abi_exactly():
    settings = config(
        pace=1, sigma=[0.3], compression_threshold=1.0, recursive_merge=True
    )
    eager = CartesianOPES(settings).double().eval()
    scripted = torch.jit.script(CartesianOPES(settings).double().eval())
    initial = eager.initialize_state(8)
    trace = _inputs(eager, initial, 3.10, 0)
    ordered = _capture_opes_joint(
        eager, tuple(trace[name] for name in OPES_INPUTS)
    )

    reference_first = eager(_inputs(eager, initial, 3.10, 0))
    reference_second = eager(
        _inputs(eager, _state(reference_first), -3.10, 1)
    )

    ts_first = scripted(_inputs(eager, initial, 3.10, 0))
    exported_second_values = ordered(
        *(
            _inputs(eager, _state(ts_first), -3.10, 1)[name]
            for name in OPES_INPUTS
        )
    )
    _assert_outputs(exported_second_values, reference_second)

    exported_first_values = ordered(
        *(_inputs(eager, initial, 3.10, 0)[name] for name in OPES_INPUTS)
    )
    exported_first = dict(zip(OPES_OUTPUTS, exported_first_values))
    ts_second = scripted(
        _inputs(eager, _state(exported_first), -3.10, 1)
    )
    for name in OPES_OUTPUTS:
        if reference_second[name].dtype.is_floating_point:
            torch.testing.assert_close(
                ts_second[name], reference_second[name], rtol=1.0e-10, atol=1.0e-10
            )
        else:
            assert torch.equal(ts_second[name], reference_second[name]), name
