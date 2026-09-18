from dataclasses import replace

import pytest
import torch

from pydyn.sampling.runtime import BiasRuntime
from .models import MODES, make_bundle


@pytest.mark.parametrize("mode", MODES)
def test_transaction_and_restart(tmp_path, mode):
    bundle, config, inputs = make_bundle(tmp_path, mode)
    runtime = BiasRuntime(bundle.manifest, config, device="cpu", log_dir=tmp_path / "logs")
    geometry = [inputs[key] for key in ("positions", "cell", "side_array")]
    for step in range(5):
        before = runtime.state_dict()
        first = runtime.evaluate(*geometry)
        if mode == "opes":
            from pydyn.sampling.base.artifact import OPES_OUTPUTS
            assert set(first.values) == set(OPES_OUTPUTS)
        second = runtime.evaluate(*geometry)
        assert runtime.last_step == step - 1
        for key, value in runtime.state.items():
            torch.testing.assert_close(value, before["state"][key], rtol=0, atol=0)
        for key in first.values:
            torch.testing.assert_close(first.values[key], second.values[key], rtol=1e-10, atol=1e-10)
        runtime.commit(first)
        with pytest.raises(ValueError, match="stale"):
            runtime.commit(second)
    restored = BiasRuntime(bundle.manifest, config, device="cpu")
    restored.load_state_dict(runtime.state_dict())
    for key, value in runtime.evaluate(*geometry).values.items():
        torch.testing.assert_close(value, restored.evaluate(*geometry).values[key])
    if mode in ("metad", "wtmetad"):
        assert runtime.state["saved_cv_nums"].item() == 2
        assert len((tmp_path / "logs/GASGaussian.txt").read_text().splitlines()) == 2
    assert runtime.last_step == 4
    if mode != "opes":
        import numpy as np
        cvlog = np.loadtxt(tmp_path / "logs/GASCVlog.txt")
        assert cvlog.shape == (5, 3)  # Legacy bias, cv, mean_force; no injected step column.
        np.testing.assert_array_equal(np.loadtxt(tmp_path / "logs/GASCVsteps.txt"), np.arange(5))


def test_manifest_and_edge_rejection(tmp_path):
    bundle, config, inputs = make_bundle(tmp_path, "static")
    with pytest.raises(ValueError, match="cv_size"):
        BiasRuntime(bundle.manifest, replace(config, cv_size=2), device="cpu")
    runtime = BiasRuntime(bundle.manifest, config, device="cpu")
    with pytest.raises(ValueError, match="index out of bounds"):
        runtime.evaluate(inputs["positions"], inputs["cell"], torch.tensor([[0, 2]]))
    with pytest.raises(OverflowError, match="per-atom"):
        runtime.evaluate(inputs["positions"], inputs["cell"], torch.tensor([[0, 1]] * 9))


def test_static_force_and_strain_derivatives(tmp_path):
    bundle, config, inputs = make_bundle(tmp_path, "static")
    runtime = BiasRuntime(bundle.manifest, config, device="cpu")
    pos, cell, edges = (inputs[key] for key in ("positions", "cell", "side_array"))
    result = runtime.evaluate(pos, cell, edges).values
    epsilon = 1e-6
    plus, minus = pos.clone(), pos.clone()
    plus[1, 0] += epsilon
    minus[1, 0] -= epsilon
    force = -(runtime.evaluate(plus, cell, edges).values["bias"] -
              runtime.evaluate(minus, cell, edges).values["bias"]) / (2 * epsilon)
    torch.testing.assert_close(force, result["forces"][1, 0], rtol=1e-5, atol=1e-8)
    strain_plus, strain_minus = torch.eye(3, dtype=torch.double), torch.eye(3, dtype=torch.double)
    strain_plus[0, 0] += epsilon
    strain_minus[0, 0] -= epsilon
    virial = -(runtime.evaluate(pos @ strain_plus, cell @ strain_plus, edges).values["bias"] -
               runtime.evaluate(pos @ strain_minus, cell @ strain_minus, edges).values["bias"]) / (2 * epsilon)
    torch.testing.assert_close(virial, result["virial"][0], rtol=1e-5, atol=1e-8)
    # Nonorthogonal cell and all nine strain entries, away from MIC boundaries.
    skew = torch.tensor([[12., 0., 0.], [1.2, 12., 0.], [0.5, 0.4, 12.]], dtype=torch.double)
    shifted = pos.clone()
    shifted[1, 1:] += torch.tensor([0.3, 0.2], dtype=torch.double)
    packed = runtime.evaluate(shifted, skew, edges).values["virial"]
    matrix = packed[torch.tensor([0, 3, 4, 6, 1, 5, 7, 8, 2])].reshape(3, 3)
    for i in range(3):
        for j in range(3):
            plus, minus = torch.eye(3, dtype=torch.double), torch.eye(3, dtype=torch.double)
            plus[i, j] += epsilon
            minus[i, j] -= epsilon
            derivative = -(runtime.evaluate(shifted @ plus, skew @ plus, edges).values["bias"] -
                           runtime.evaluate(shifted @ minus, skew @ minus, edges).values["bias"]) / (2 * epsilon)
            torch.testing.assert_close(derivative, matrix[i, j], rtol=1e-5, atol=1e-8)


def test_cvonly_empty_and_wrapped_geometry(tmp_path):
    bundle, config, inputs = make_bundle(tmp_path, "cvonly")
    runtime = BiasRuntime(bundle.manifest, config, device="cpu")
    pos, cell, edges = (inputs[key] for key in ("positions", "cell", "side_array"))
    reference = runtime.evaluate(pos, cell, edges).values
    wrapped = pos.clone()
    wrapped[1] += cell[0]
    for edge_set in (edges[:1], edges):
        torch.testing.assert_close(reference["cv_now"], runtime.evaluate(wrapped, cell, edge_set).values["cv_now"])
    empty = runtime.evaluate(pos, cell, edges[:0]).values
    assert empty["cv_now"].shape == (1,)
    assert all(torch.count_nonzero(empty[key]).item() == 0 for key in ("bias", "forces", "virial"))


def test_capacity_and_checkpoint_corruption_are_explicit(tmp_path):
    bundle, config, inputs = make_bundle(tmp_path, "metad")
    runtime = BiasRuntime(bundle.manifest, config, device="cpu")
    geometry = [inputs[key] for key in ("positions", "cell", "side_array")]
    for _ in range(65):
        runtime.commit(runtime.evaluate(*geometry))
    saved = runtime.state_dict()
    assert saved["state"]["saved_cv_nums"].item() == 32
    runtime.commit(runtime.evaluate(*geometry))  # Nondepositing step is still valid.
    with pytest.raises(OverflowError, match="history capacity"):
        runtime.evaluate(*geometry)
    assert runtime.last_step == 65
    saved["state"]["saved_cv_nums"].fill_(33)
    with pytest.raises(ValueError, match="capacity"):
        runtime.load_state_dict(saved)
    with pytest.raises(ValueError, match="atom order"):
        BiasRuntime(bundle.manifest, replace(config, atomic_numbers=(6, 8)), device="cpu")


def test_opes_overflow_and_metadata_rejected(tmp_path):
    bundle, config, _ = make_bundle(tmp_path, "opes")
    runtime = BiasRuntime(bundle.manifest, config, device="cpu")
    saved = runtime.state_dict()
    saved["state"]["opes_state_scalars"][12] = 1
    with pytest.raises(OverflowError, match="OPES kernel capacity"):
        runtime.load_state_dict(saved)
    saved = runtime.state_dict()
    saved["state"]["opes_state_metadata"][0] += 0.01
    with pytest.raises(ValueError, match="metadata mismatch"):
        runtime.load_state_dict(saved)
