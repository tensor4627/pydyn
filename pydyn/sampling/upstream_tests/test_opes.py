from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pydyn.sampling.upstream_tests.opes_models import CartesianOPES, FloodingCartesianOPES


def config(**overrides):
    opes = {
        "mode": "METAD",
        "temperature": 300.0,
        "barrier": 0.2,
        "bias_factor": 8.0,
        "pace": 2,
        "sigma": [0.4],
        "fixed_sigma": True,
        "compression_threshold": 1.0,
        "periodic_min": [0.0],
        "periodic_max": [0.0],
        "calc_work": True,
    }
    opes.update(overrides)
    return {"Settings": {"cv_size": 1}, "OPES": opes}


def one_input(model, state, value: float, step: int):
    inputs = dict(state)
    inputs.update(
        {
            "positions": torch.tensor([[value, 0.0, 0.0]], dtype=torch.double),
            "cell": torch.eye(3, dtype=torch.double),
            "side_array": torch.empty((0, 2), dtype=torch.long),
            "opes_step": torch.tensor(step, dtype=torch.int64),
        }
    )
    return model(inputs)


def state_from_output(output):
    return {
        key: output[key]
        for key in (
            "opes_kernel_centers",
            "opes_kernel_sigmas",
            "opes_kernel_heights",
            "opes_state_scalars",
            "opes_sigma0",
            "opes_av_cv",
            "opes_av_m2",
            "opes_state_metadata",
        )
    }


def test_opes_fixed_sigma_update_order_and_plumed_formula():
    model = CartesianOPES(config()).double()
    state = model.initialize_state(16)

    first = one_input(model, state, 0.25, 0)
    assert first["bias"].item() == pytest.approx(-model.barrier, abs=1.0e-12)
    assert first["opes_deposited"].item() == 0.0
    assert first["opes_nker"].item() == 0.0

    second = one_input(model, state_from_output(first), 0.25, 2)
    assert second["opes_deposited"].item() == 1.0
    assert second["opes_nker"].item() == 1.0
    expected_weight = torch.exp(torch.tensor(-model.barrier / model.kbt)).item()
    assert second["opes_kernel_heights"][0].item() == pytest.approx(expected_weight)

    third = one_input(model, state_from_output(second), 0.25, 3)
    assert third["opes_probability"].item() == pytest.approx(
        (1.0 - model.val_at_cutoff) / 2.0, rel=1.0e-12
    )
    assert third["opes_zed"].item() == pytest.approx(
        (1.0 - model.val_at_cutoff) / 2.0, rel=1.0e-12
    )
    expected_bias = model.kbt * model.bias_prefactor * torch.log(
        torch.tensor(1.0 + model.epsilon, dtype=torch.double)
    ).item()
    assert third["bias"].item() == pytest.approx(expected_bias, abs=1.0e-12)


def test_opes_compresses_and_merges_across_periodic_boundary():
    cfg = config(
        pace=1,
        sigma=[0.3],
        periodic_min=[-torch.pi],
        periodic_max=[torch.pi],
        compression_threshold=1.0,
    )
    model = CartesianOPES(cfg).double()
    state = model.initialize_state(8)
    output = one_input(model, state, 3.10, 0)
    output = one_input(model, state_from_output(output), 3.10, 1)
    output = one_input(model, state_from_output(output), -3.10, 2)
    assert output["opes_state_scalars"][11].item() == 2.0
    assert output["opes_nker"].item() == 1.0
    assert output["opes_merge_count"].item() >= 1.0
    center = output["opes_kernel_centers"][0, 0].item()
    assert abs(abs(center) - torch.pi) < 0.08


def test_opes_explore_uses_unweighted_kernels_but_tracks_neff():
    model = CartesianOPES(config(mode="EXPLORE", pace=1)).double()
    state = model.initialize_state(8)
    output = one_input(model, state, -0.7, 0)
    output = one_input(model, state_from_output(output), -0.7, 1)
    assert output["opes_kernel_heights"][0].item() == pytest.approx(1.0)
    assert output["opes_state_scalars"][5].item() == pytest.approx(2.0)
    assert output["opes_neff"].item() > 0.0


def test_opes_flooding_exclusion_and_terminal_status():
    model = FloodingCartesianOPES(config(pace=1)).double()
    state = model.initialize_state(8)
    first = one_input(model, state, 0.0, 0)
    excluded = one_input(model, state_from_output(first), 0.0, 1)
    assert excluded["opes_excluded"].item() == 1.0
    assert excluded["opes_deposited"].item() == 0.0
    target = one_input(model, state_from_output(excluded), 1.0, 2)
    assert target["status"].item() == 1
    assert target["committor"].tolist() == [1.0]


def test_opes_torchscript_roundtrip_and_exact_state_restart(tmp_path: Path):
    model = torch.jit.script(CartesianOPES(config(pace=1)).double().eval())
    path = tmp_path / "opes.pt"
    torch.jit.save(model, str(path))
    loaded = torch.jit.load(str(path))
    state = loaded.initialize_state(16)
    output = one_input(loaded, state, -0.4, 0)
    output = one_input(loaded, state_from_output(output), -0.4, 1)
    checkpoint = {key: value.clone() for key, value in state_from_output(output).items()}

    continued = one_input(loaded, checkpoint, 0.6, 2)
    restarted_model = torch.jit.load(str(path))
    restarted = one_input(restarted_model, checkpoint, 0.6, 2)
    for key in state_from_output(continued):
        assert torch.equal(continued[key], restarted[key])
    assert torch.equal(continued["bias"], restarted["bias"])
    assert torch.equal(continued["forces"], restarted["forces"])


def test_scripted_position_only_cv_has_defined_zero_cell_gradient():
    scripted = torch.jit.script(CartesianOPES(config(pace=2)).double())
    state = scripted.initialize_state(8)
    output = one_input(scripted, state, 0.25, 0)
    assert output["virial"].shape == (9,)
    assert torch.equal(output["virial"], torch.zeros(9, dtype=torch.double))


def test_opes_checkpoint_metadata_covers_state_evolution_options():
    model = CartesianOPES(config()).double()
    metadata = model.initialize_state(8)["opes_state_metadata"]
    assert torch.equal(metadata, model.opes_metadata)
    assert metadata.numel() == 18 + 4 * model.cv_size
    changed = CartesianOPES(config(pace=3)).double().initialize_state(8)[
        "opes_state_metadata"
    ]
    assert not torch.equal(metadata, changed)


def test_opes_capacity_failure_rolls_back_to_retryable_state():
    model = CartesianOPES(config(pace=1, sigma=[0.1])).double()
    state = model.initialize_state(1)
    output = one_input(model, state, 0.0, 0)
    output = one_input(model, state_from_output(output), 0.0, 1)
    before = {key: value.clone() for key, value in state_from_output(output).items()}
    failed = one_input(model, before, 10.0, 2)
    assert failed["opes_state_scalars"][12].item() == 1.0
    assert failed["opes_deposited"].item() == 0.0
    assert failed["opes_nker"].item() == 1.0
    assert torch.equal(
        failed["opes_state_scalars"][:12], before["opes_state_scalars"][:12]
    )
    for key in ("opes_kernel_centers", "opes_kernel_sigmas", "opes_kernel_heights"):
        assert torch.equal(failed[key], before[key])


def test_opes_adaptive_sigma_waits_for_measurement_window():
    model = CartesianOPES(
        config(sigma="ADAPTIVE", adaptive_sigma_stride=4, pace=2, sigma_min=[0.01])
    ).double()
    state = model.initialize_state(8)
    output = one_input(model, state, 0.0, 0)
    for step, value in enumerate((0.1, -0.1, 0.2), start=1):
        output = one_input(model, state_from_output(output), value, step)
        assert output["opes_nker"].item() == 0.0
    output = one_input(model, state_from_output(output), -0.2, 4)
    assert output["opes_nker"].item() == 1.0
    assert output["opes_sigma0"][0].item() > 0.01
