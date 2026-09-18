from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from pydyn.sampling.base.artifact import (
    BIAS_INPUTS,
    ArtifactRunner,
    _active_history_inputs,
    _aoti_compile_configs,
    _capture_bias_joint,
    audit_unregistered_tensors,
    export_model_bundle,
)
from pydyn.sampling.base.bias import WTMetaDGaussianBias
from pydyn.sampling.base.analysis import WTMetaDReweighting
from pydyn.sampling.base.combine import MetaDProcedure, TorchPathSampling, WTMetaDProcedure


class CartesianWTMetaD(WTMetaDProcedure):
    def __init__(self):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.cv_dim = 1
        self.metad = WTMetaDGaussianBias(
            sigma=torch.tensor([0.25], dtype=torch.double),
            weight=torch.tensor([0.1], dtype=torch.double),
            scale=torch.tensor([1.0], dtype=torch.double),
            temp=300.0,
            bias_factor=10.0,
        )

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        del side_array
        cv = (pos[0, 0] + 0.1 * cell[0, 0]).reshape(1)
        return self.metad(cv, cv_traj, bias_traj), cv.detach()


class PositionOnlyBias(MetaDProcedure):
    def __init__(self):
        super().__init__({})
        self.cv_dim = 1

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        del cell, side_array, cv_traj
        cv = pos[0, 0].reshape(1)
        return cv.square().sum(), cv.detach()


class MinimalMonitor(TorchPathSampling):
    def _cal_commitor(self, pos, cell, side_array):
        del cell, side_array
        committor = pos[0, :1]
        return (committor[0] > 0).to(torch.int64), committor


def _bias_inputs(saved: int = 3) -> dict[str, torch.Tensor]:
    return {
        "positions": torch.tensor(
            [[0.2, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=torch.double
        ),
        "cell": torch.diag(torch.tensor([8.0, 9.0, 10.0], dtype=torch.double)),
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        "cv_traj": torch.linspace(-0.5, 0.5, 6, dtype=torch.double).reshape(-1, 1),
        "bias_traj": torch.linspace(0.0, 0.1, 6, dtype=torch.double),
        "saved_cv_nums": torch.tensor(saved, dtype=torch.int32),
    }


@pytest.mark.parametrize(
    ("saved", "edge_count"), [(0, 0), (1, 1), (6, 2), (6, 8)]
)
def test_bias_joint_export_matches_legacy_for_dynamic_history(
    saved: int, edge_count: int
):
    model = CartesianWTMetaD().double().eval()
    raw = _bias_inputs(saved)
    if edge_count == 0:
        raw["side_array"] = torch.empty((0, 2), dtype=torch.int64)
    else:
        raw["side_array"] = torch.tensor(
            ([[0, 1], [1, 0]] * 4)[:edge_count], dtype=torch.int64
        )
    legacy = model(dict(raw))
    trace = _active_history_inputs(_bias_inputs(3), 6)
    trace_ordered = tuple(trace[name] for name in BIAS_INPUTS)
    adapter = _capture_bias_joint(model, trace_ordered)
    edge_dim = torch.export.Dim("n_edges", min=0, max=8)
    history_dim = torch.export.Dim("history_size", min=0, max=6)
    exported = torch.export.export(
        adapter,
        trace_ordered,
        dynamic_shapes=(None, None, {0: edge_dim}, {0: history_dim}, {0: history_dim}, None),
        strict=False,
    )
    active = _active_history_inputs(raw, 6)
    ordered = tuple(active[name] for name in BIAS_INPUTS)
    actual = exported.module()(*ordered)
    expected = (legacy["cv_now"], legacy["bias"], legacy["forces"], legacy["virial"])
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference, rtol=1.0e-10, atol=1.0e-10)


def test_bias_joint_materializes_disconnected_cell_gradient_without_zero_link():
    model = PositionOnlyBias().double().eval()
    raw = _bias_inputs(0)
    active = _active_history_inputs(raw, 6)
    ordered = tuple(active[name] for name in BIAS_INPUTS)
    cv, bias, forces, virial = _capture_bias_joint(model, ordered)(*ordered)
    torch.testing.assert_close(cv, raw["positions"][0, :1])
    torch.testing.assert_close(bias, raw["positions"][0, 0].square())
    assert forces[0, 0] != 0
    assert torch.count_nonzero(virial) == 0


def test_torchscript_bundle_manifest_and_runner(tmp_path: Path):
    model = MinimalMonitor({}).double().eval()
    inputs = {
        "positions": torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.double),
        "cell": torch.eye(3, dtype=torch.double),
        "side_array": torch.empty((0, 2), dtype=torch.int64),
    }
    bundle = export_model_bundle(
        model,
        inputs,
        tmp_path / "GASCVModel",
        route="monitor",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    assert bundle.torchscript and bundle.torchscript.is_file()
    manifest = json.loads(bundle.manifest.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["route"] == "monitor"
    assert manifest["artifact_backends"] == ["torchscript"]
    assert manifest["scientific"]["model_name"] == "MinimalMonitor"
    assert manifest["scientific"]["cv_components"] == [
        {
            "index": 0,
            "name": "cv_0",
            "unit": "model_native_unspecified",
            "level": "model_defined",
            "periodic": False,
            "period_min": None,
            "period_max": None,
            "reducer": "model_defined",
        }
    ]
    assert manifest["scientific"]["monitor"]["status_vocabulary"] == "model_defined"
    assert manifest["abi"]["input_names"] == ["positions", "cell", "side_array"]
    assert manifest["artifacts"]["torchscript"]["sha256"]
    output = ArtifactRunner(bundle.manifest)(inputs)
    assert int(output["status"].item()) == 1
    torch.testing.assert_close(output["commitor"], torch.tensor([0.2], dtype=torch.double))


def test_registered_tensor_audit_includes_path():
    class Bad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.ones(1)

    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = Bad()

    assert audit_unregistered_tensors(Parent()) == ["child.value"]


def test_opes_aoti_compile_options_are_mandatory_and_route_scoped():
    requested = {"allow_buffer_reuse": True, "inplace_buffers": True}
    opes = _aoti_compile_configs("opes", {"pygas.route": "opes"}, requested)
    monitor = _aoti_compile_configs(
        "monitor", {"pygas.route": "monitor"}, requested
    )

    assert opes["allow_buffer_reuse"] is False
    assert opes["inplace_buffers"] is False
    assert monitor["allow_buffer_reuse"] is True
    assert monitor["inplace_buffers"] is True
    assert opes["aot_inductor.metadata"] == {"pygas.route": "opes"}


def test_wtmetad_reweighting_reads_parameters_from_bundle_manifest(tmp_path: Path):
    bundle = export_model_bundle(
        CartesianWTMetaD().double().eval(),
        _bias_inputs(0),
        tmp_path / "GASCVModel",
        route="bias",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    reweighting = WTMetaDReweighting.from_artifact(bundle.manifest)
    torch.testing.assert_close(
        reweighting.bias.sigma, torch.tensor([0.25], dtype=torch.double)
    )
    assert reweighting.bias.temper == pytest.approx(300.0)
    assert reweighting.bias.bias_factor == pytest.approx(10.0)


def test_aoti_runner_rejects_manifest_artifact_hash_mismatch(tmp_path: Path):
    package = tmp_path / "GASCVModel.pt2"
    package.write_bytes(b"not-a-real-package")
    manifest = {
        "schema": "pygas-artifact-v1",
        "schema_version": 1,
        "abi_version": 1,
        "route": "monitor",
        "deployment_backend": "aoti",
        "toolchain": {"torch_version": torch.__version__},
        "artifacts": {
            "aoti": {
                "path": package.name,
                "sha256": "0" * 64,
            }
        },
    }
    (tmp_path / "GASCVModel.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ArtifactRunner(package, device="cuda")
