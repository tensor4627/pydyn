from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from ase import Atoms
from ase.io import read, write

from pydyn.sampling.base.combine import CVOnlyProcedure, TorchPathSampling
from pydyn.sampling.base.bias import MetaDGaussianBias


ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT.parents[1] / "agents" / "skills"
BIAS_ASSETS = SKILLS / "pygas-build-bias-model" / "assets"
CV_ASSETS = SKILLS / "pygas-build-cv-model" / "assets"
MONITOR_ASSETS = SKILLS / "pygas-build-monitor-model" / "assets"
CONTRACT_SCRIPTS = SKILLS / "pygas-check-gpumd-contract" / "scripts"
TRAJ_SCRIPT = SKILLS / "pygas-analyze-trajectory" / "scripts" / "analyze_trajectory.py"
REWEIGHT_SCRIPT = (
    SKILLS / "pygas-reweight-metad" / "scripts" / "analyze_cvlog_convergence.py"
)
WORKSPACE_SCRIPT = SKILLS / "pygas-manage-workspace" / "scripts" / "manage_workspace.py"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )


def structure() -> Atoms:
    return Atoms(
        "H2",
        positions=[[4.5, 5.0, 5.0], [5.5, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )


class PerAtomX(CVOnlyProcedure):
    def __init__(self):
        super().__init__({})
        self.cv_dim = 2

    def _cal_cv(self, pos, cell, side_array):
        return pos[:, 0]


class MinimalMonitor(TorchPathSampling):
    def __init__(self):
        super().__init__({})

    def _cal_commitor(self, pos, cell, side_array):
        return torch.zeros((), dtype=torch.int64), pos[:, 0].mean().reshape(1)


def test_path_sampling_constructor_regression() -> None:
    model = MinimalMonitor()
    assert isinstance(model, TorchPathSampling)


def test_cvonly_three_key_contract() -> None:
    atoms = structure()
    outputs = PerAtomX()({
        "positions": torch.as_tensor(atoms.positions, dtype=torch.double),
        "cell": torch.as_tensor(atoms.cell.array, dtype=torch.double),
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
    })
    assert outputs["bias"].shape == torch.Size([])
    assert outputs["virial"].shape == (9,)
    assert outputs["forces"].dtype == torch.double


def test_metad_from_dict_default_scale() -> None:
    model = MetaDGaussianBias.from_dict({
        "Settings": {"device": torch.device("cpu"), "dtype": torch.double},
        "MetaDGaussianBias": {
            "sigma": torch.tensor([0.1, 0.2], dtype=torch.double),
            "weight": torch.tensor([0.01], dtype=torch.double),
        },
    })
    assert torch.equal(model.scale, torch.ones(2, dtype=torch.double))


def test_bias_build_validate_annotate_and_reweight(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "wt.pt"
    write(xyz, structure(), format="extxyz")
    run(
        BIAS_ASSETS / "build_wtmetad_cn.py",
        xyz,
        pt,
        "--sigma",
        "0.1",
        "--weight",
        "0.01",
        "--temp",
        "300",
        "--gamma",
        "10",
    )
    validated = run(
        CONTRACT_SCRIPTS / "validate_model.py",
        pt,
        xyz,
        "--mode",
        "bias",
        "--cutoff",
        "2.5",
        "--cv-size",
        "1",
        "--history-size",
        "2",
    )
    assert json.loads(validated.stdout)["ok"] is True

    trajectory = tmp_path / "traj.extxyz"
    second = structure()
    second.positions[1, 0] += 0.2
    write(trajectory, [structure(), second], format="extxyz")
    annotated = tmp_path / "annotated.extxyz"
    table = tmp_path / "cv.csv"
    cv_time = tmp_path / "cv-time.png"
    run(
        TRAJ_SCRIPT,
        pt,
        trajectory,
        "--output",
        annotated,
        "--csv",
        table,
        "--plot",
        cv_time,
        "--cutoff",
        "2.5",
        "--cv-size",
        "1",
        "--attach",
        "structure",
    )
    frames = read(annotated, index=":")
    assert len(frames) == 2
    assert all("pygas_cv_0" in atoms.info for atoms in frames)
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 3
    assert cv_time.exists()

    gaussian = tmp_path / "GASGaussian.txt"
    np.savetxt(gaussian, np.array([[0.0, 1.0], [0.01, 1.1], [0.02, 1.2]]))
    fes_yaml = tmp_path / "fes.yaml"
    fes_yaml.write_text("grid_min: [0.5]\ngrid_max: [1.5]\ngrid_bins: [10]\n", encoding="utf-8")
    rbias = tmp_path / "rbias.txt"
    fes = tmp_path / "fes.txt"
    png = tmp_path / "fes.png"
    run(
        "-m",
        "pydyn.sampling.entrypoints.cli",
        "reweight",
        pt,
        gaussian,
        fes_yaml,
        "--rbias-out",
        rbias,
        "--fes-out",
        fes,
        "--png-out",
        png,
    )
    assert rbias.exists() and fes.exists() and png.exists()


def test_recover_cvlog_hills_and_convergence(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "wt.pt"
    write(xyz, structure(), format="extxyz")
    run(
        BIAS_ASSETS / "build_wtmetad_cn.py",
        xyz,
        pt,
        "--sigma",
        "0.1",
        "--weight",
        "0.01",
        "--temp",
        "300",
        "--gamma",
        "10",
    )

    ratio = 2
    sigma = 0.1
    weight = 0.01
    denominator = 8.617343e-5 * 300.0 * 9.0
    centers: list[float] = []
    heights: list[float] = []
    rows = []
    for index in range(21):
        cv = 0.9 + 0.01 * np.sin(index)
        bias = float(
            sum(height * np.exp(-0.5 * ((cv - center) / sigma) ** 2) for center, height in zip(centers, heights))
        )
        rows.append((bias, cv, 0.0))
        if index > 0 and index % ratio == 0:
            centers.append(cv)
            heights.append(weight * np.exp(-bias / denominator))
    cvlog = tmp_path / "GASCVlog-test.txt"
    np.savetxt(cvlog, np.asarray(rows))
    gascfg = tmp_path / "GAScfg.yaml"
    gascfg.write_text(
        "cv_log_interval: 2\ncv_storage_interval: 4\ncv_size: 1\nmax_cv_nums: 100\n",
        encoding="utf-8",
    )
    output = tmp_path / "analysis"
    run(
        REWEIGHT_SCRIPT,
        pt,
        gascfg,
        cvlog,
        "--output-dir",
        output,
        "--grid-bins",
        "100",
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    trajectory = summary["trajectories"]["test"]
    assert trajectory["hill_count"] == 10
    assert trajectory["phase_validation"]["rmse_eV"] < 1.0e-12
    assert (output / "GASGaussian-recovered-test.txt").exists()
    assert (output / "fes_convergence.png").exists()


def test_umbrella_build_and_validate(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "umbrella.pt"
    write(xyz, structure(), format="extxyz")
    run(
        BIAS_ASSETS / "build_umbrella_cn.py",
        xyz,
        pt,
        "--center",
        "0.5",
        "--force-constant",
        "2.0",
    )
    result = run(
        CONTRACT_SCRIPTS / "validate_model.py",
        pt,
        xyz,
        "--mode",
        "bias",
        "--cutoff",
        "2.5",
        "--cv-size",
        "1",
    )
    assert json.loads(result.stdout)["mode"] == "bias"


def test_monitor_build_validate_and_config(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "monitor.pt"
    cfg = tmp_path / "GAScfg.yaml"
    write(xyz, structure(), format="extxyz")
    run(
        MONITOR_ASSETS / "build_path_cn.py",
        xyz,
        pt,
        "--basin-a-max",
        "0.5",
        "--basin-b-min",
        "1.5",
    )
    result = run(
        CONTRACT_SCRIPTS / "validate_model.py",
        pt,
        xyz,
        "--mode",
        "monitor",
        "--cutoff",
        "2.5",
        "--cv-size",
        "1",
    )
    assert json.loads(result.stdout)["mode"] == "monitor"
    config = run(
        CONTRACT_SCRIPTS / "write_gascfg.py",
        xyz,
        cfg,
        "--mode",
        "path",
        "--model",
        pt.name,
        "--cv-size",
        "1",
        "--neighbor-rc",
        "2.5",
        "--max-neighbors",
        "16",
    )
    payload = json.loads(config.stdout)
    assert payload["run_in"].startswith("PathSampling")
    assert "n_atoms: 2" in cfg.read_text(encoding="utf-8")


def test_per_atom_cvonly_annotation(tmp_path: Path) -> None:
    pt = tmp_path / "atom.pt"
    torch.jit.script(PerAtomX().to(dtype=torch.double).eval()).save(str(pt))
    trajectory = tmp_path / "traj.extxyz"
    output = tmp_path / "atom-annotated.extxyz"
    table = tmp_path / "atom.csv"
    write(trajectory, [structure(), structure()], format="extxyz")
    run(
        TRAJ_SCRIPT,
        pt,
        trajectory,
        "--output",
        output,
        "--csv",
        table,
        "--cutoff",
        "2.5",
        "--cv-size",
        "2",
        "--attach",
        "atom",
    )
    frames = read(output, index=":")
    assert all(frames[i].arrays["pygas_cv"].shape == (2,) for i in range(2))
    assert np.allclose(frames[0].arrays["pygas_cv"], structure().positions[:, 0])


def test_cvonly_template_validate_and_annotate(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "cvonly.pt"
    output = tmp_path / "cvonly-annotated.extxyz"
    table = tmp_path / "cvonly.csv"
    write(xyz, structure(), format="extxyz")
    run(CV_ASSETS / "build_cvonly_cn.py", xyz, pt, "--level", "atom")
    result = run(
        CONTRACT_SCRIPTS / "validate_model.py",
        pt,
        xyz,
        "--mode",
        "cvonly",
        "--cutoff",
        "2.5",
        "--cv-size",
        "2",
    )
    assert json.loads(result.stdout)["mode"] == "cvonly"
    automatic = run(
        CONTRACT_SCRIPTS / "validate_model.py",
        pt,
        xyz,
        "--cutoff",
        "2.5",
        "--cv-size",
        "2",
    )
    automatic_payload = json.loads(automatic.stdout)
    assert automatic_payload["mode"] == "bias"
    assert any("rerun with --mode cvonly" in warning for warning in automatic_payload["warnings"])
    run(
        TRAJ_SCRIPT,
        pt,
        xyz,
        "--output",
        output,
        "--csv",
        table,
        "--cutoff",
        "2.5",
        "--cv-size",
        "2",
        "--attach",
        "atom",
    )
    assert read(output).arrays["pygas_cv"].shape == (2,)


def test_workspace_layout_and_status(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    pt = tmp_path / "model.pt"
    workspace = tmp_path / "workspace"
    write(xyz, structure(), format="extxyz")
    torch.jit.script(PerAtomX().to(dtype=torch.double).eval()).save(str(pt))
    created = run(
        WORKSPACE_SCRIPT,
        "init",
        "h2-wtmetad",
        "--workspace",
        workspace,
        "--structure",
        xyz,
        "--model",
        pt,
        "--mode",
        "bias",
        "--gaussian",
        "GASGaussian.txt",
        "--cv-size",
        "1",
        "--neighbor-rc",
        "2.5",
        "--max-neighbors",
        "16",
    )
    task = workspace / "h2-wtmetad"
    created_payload = json.loads(created.stdout)
    assert created_payload["model_exists"] is True
    assert created_payload["deployment_backend"] == "torchscript"
    assert (task / "input" / xyz.name).is_file()
    assert (task / "simulation" / "GAScfg.yaml").is_file()
    snippet = (task / "results" / "run.in.snippet").read_text(encoding="utf-8")
    assert "GASMD ../simulation/GASCVModel.pt ../simulation/GAScfg.yaml GASGaussian.txt" in snippet
    assert "n_atoms: 2" in (task / "simulation" / "GAScfg.yaml").read_text(encoding="utf-8")
    status = run(WORKSPACE_SCRIPT, "status", "h2-wtmetad", "--workspace", workspace)
    payload = json.loads(status.stdout)
    assert payload["required_files"]["model"] is True
    assert payload["required_files"]["gascfg"] is True
    task_yaml = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8"))
    assert task_yaml["simulation"]["artifact_formats"] == ["torchscript"]


def test_workspace_manifest_input_copies_complete_dual_bundle(tmp_path: Path) -> None:
    xyz = tmp_path / "model.extxyz"
    write(xyz, structure(), format="extxyz")
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "GASCVModel.pt").write_bytes(b"legacy")
    (source / "GASCVModel.pt2").write_bytes(b"aoti")
    artifact_manifest = source / "GASCVModel.manifest.json"
    artifact_manifest.write_text(
        json.dumps(
            {
                "deployment_backend": "aoti",
                "artifacts": {
                    "torchscript": {"path": "GASCVModel.pt"},
                    "aoti": {"path": "GASCVModel.pt2"},
                },
            }
        ),
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    created = run(
        WORKSPACE_SCRIPT,
        "init",
        "dual-bundle",
        "--workspace",
        workspace,
        "--structure",
        xyz,
        "--model",
        artifact_manifest,
        "--mode",
        "bias",
        "--cv-size",
        "1",
        "--neighbor-rc",
        "2.5",
        "--max-neighbors",
        "16",
    )
    payload = json.loads(created.stdout)
    assert payload["deployment_backend"] == "aoti"
    task = workspace / "dual-bundle" / "simulation"
    assert (task / "GASCVModel.pt").read_bytes() == b"legacy"
    assert (task / "GASCVModel.pt2").read_bytes() == b"aoti"
    assert (task / "GASCVModel.manifest.json").is_file()
    assert "GASCVModel.pt2" in (
        workspace / "dual-bundle" / "results" / "run.in.snippet"
    ).read_text(encoding="utf-8")


def test_auto_rejects_ambiguous_length_n(tmp_path: Path) -> None:
    pt = tmp_path / "atom.pt"
    torch.jit.script(PerAtomX().to(dtype=torch.double).eval()).save(str(pt))
    trajectory = tmp_path / "traj.extxyz"
    write(trajectory, structure(), format="extxyz")
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAJ_SCRIPT),
            str(pt),
            str(trajectory),
            "--output",
            str(tmp_path / "out.extxyz"),
            "--csv",
            str(tmp_path / "out.csv"),
            "--cutoff",
            "2.5",
            "--cv-size",
            "2",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0
    assert "ambiguous" in proc.stderr
