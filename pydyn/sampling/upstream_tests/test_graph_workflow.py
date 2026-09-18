from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from ase import Atoms
from ase.io import write

import pydyn.sampling.base as base
from pydyn.sampling.base.colvar import CoordNum, PairwiseDistanceMean, PeriodicTorsion
from pydyn.sampling.base.combine import CVOnlyProcedure
from pydyn.sampling.base.neighbor import PCVectorLB, PCVectorTypesFilter
from pydyn.sampling.base.switch import LessThanCubic
from pydyn.sampling.tools.cv_bias_gui_server import (
    DEFAULT_WORK_ROOT,
    _graph_bundle,
    _load_simple_yaml,
    _safe_abs_or_rel_path,
    _validate_picked_directory,
    _resolve_work_root,
    _resolve_workspace_root,
    build_catalog,
)
from pydyn.sampling.tools.graph_workflow import render_workflow_script, validate_graph, workflow_markdown


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT.parents[1] / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "validate_model.py"


class DirectCoordNum(CVOnlyProcedure):
    """The hand-written reference for the default visual CVOnly graph."""

    def __init__(self) -> None:
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.cv = CoordNum(2, LessThanCubic(0.8, 1.4))
        self.cv_dim = 1

    def _cal_cv(self, pos, cell, side_array):
        pcvector = self.neighbor.forward(pos, cell, side_array)
        value = self.cv.forward(pcvector, side_array)
        return value.reshape(-1).mean().unsqueeze(0)


def structure() -> Atoms:
    return Atoms(
        "H2",
        positions=[[4.5, 5.0, 5.0], [5.5, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )


def graph(mode: str, xyz: Path, pt: Path, neighbor_name: str = "PCVectorLB") -> dict:
    nodes = [
        {"id": "input", "kind": "input", "title": "Inputs", "position": {"x": 0, "y": 0}},
        {
            "id": "neighbor",
            "kind": "neighbor",
            "title": "Neighbor",
            "alias": "neighbor",
            "class_name": neighbor_name,
            "params": (
                {"internal_dtype": "None"}
                if neighbor_name == "PCVectorLB"
                else {"bonds": "torch.tensor([[1, 1]], dtype=torch.long)", "internal_dtype": "None"}
            ),
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "switch",
            "kind": "switch",
            "title": "Switch",
            "alias": "switch",
            "class_name": "LessThanCubic",
            "params": {"d0": "0.8", "dmax": "1.4"},
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "cv",
            "kind": "cv",
            "title": "CN",
            "alias": "coordnum",
            "class_name": "CoordNum",
            "params": {"internal_dtype": "None"},
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "reduce",
            "kind": "reduce",
            "title": "Mean",
            "alias": "mean_cv",
            "params": {"operation": "mean"},
            "position": {"x": 0, "y": 0},
        },
        {"id": "collect", "kind": "collect", "title": "Collect CV", "position": {"x": 0, "y": 0}},
        {"id": "output", "kind": "output", "title": "Outputs", "position": {"x": 0, "y": 0}},
    ]
    edges = [
        ("input", "pos", "neighbor", "pos"),
        ("input", "cell", "neighbor", "cell"),
        ("input", "side_array", "neighbor", "side_array"),
        ("neighbor", "pcvector", "cv", "pcvector"),
        ("neighbor", "side_array", "cv", "side_array"),
        ("switch", "switch", "cv", "switch_func"),
        ("cv", "value", "reduce", "value"),
        ("reduce", "value", "collect", "value"),
        ("collect", "cv", "output", "cv"),
    ]
    if mode == "metad":
        nodes.insert(
            -1,
            {
                "id": "bias",
                "kind": "bias",
                "title": "MetaD",
                "alias": "bias",
                "class_name": "MetaDGaussianBias",
                "params": {
                    "sigma": "torch.tensor([0.1])",
                    "weight": "torch.tensor([0.01])",
                    "scale": "torch.tensor([1.0])",
                    "clamp_factor": "5",
                },
                "position": {"x": 0, "y": 0},
            },
        )
        edges.extend(
            [
                ("collect", "cv", "bias", "cv"),
                ("input", "cv_traj", "bias", "cv_traj"),
                ("input", "bias_traj", "bias", "bias_traj"),
                ("bias", "bias", "output", "bias"),
            ]
        )
    return {
        "version": 1,
        "mode": mode,
        "settings": {
            "class_name": f"Graph{mode}",
            "atoms_path": str(xyz),
            "pt_path": str(pt),
            "dtype_expr": "torch.double",
            "device_expr": "torch.device('cpu')",
            "cv_internal_dtype_expr": "None",
            "cutoff": 2.5,
            "opes": {
                "mode": "METAD",
                "temperature": 300.0,
                "barrier": 0.2,
                "bias_factor": 8.0,
                "pace": 1,
                "sigma": [0.1],
                "fixed_sigma": True,
                "compression_threshold": 1.0,
                "periodic_min": [0.0],
                "periodic_max": [0.0],
            },
        },
        "nodes": nodes,
        "edges": [
            {"id": f"e{i}", "source": {"node": a, "port": b}, "target": {"node": c, "port": d}}
            for i, (a, b, c, d) in enumerate(edges)
        ],
    }


def run_script(script: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def skew_cell() -> torch.Tensor:
    return torch.tensor(
        [[4.0, 0.0, 0.0], [1.2, 3.7, 0.0], [0.4, 0.6, 4.3]],
        dtype=torch.double,
    )


def test_types_filter_preserves_cell_derivative() -> None:
    positions = torch.tensor([[0.1, 0.0, 0.0], [3.1, 0.0, 0.0]], dtype=torch.double)
    side_array = torch.tensor([[0, 1]], dtype=torch.long)
    numbers = torch.tensor([31, 7], dtype=torch.long)
    bonds = torch.tensor([[31, 7]], dtype=torch.long)
    reference_cell = torch.eye(3, dtype=torch.double).mul(4.0).requires_grad_()
    reference_pos = positions.clone().requires_grad_()
    reference = PCVectorLB()(reference_pos, reference_cell, side_array).sum()
    reference_pos_grad, reference_cell_grad = torch.autograd.grad(reference, (reference_pos, reference_cell))
    filtered_cell = torch.eye(3, dtype=torch.double).mul(4.0).requires_grad_()
    filtered_pos = positions.clone().requires_grad_()
    value, filtered_edges = PCVectorTypesFilter(numbers, bonds)(filtered_pos, filtered_cell, side_array)
    filtered_pos_grad, filtered_cell_grad = torch.autograd.grad(value.sum(), (filtered_pos, filtered_cell))
    assert torch.equal(filtered_edges, side_array)
    assert torch.allclose(filtered_pos_grad, reference_pos_grad)
    assert torch.allclose(filtered_cell_grad, reference_cell_grad)
    assert filtered_cell_grad[0, 0].item() != 0.0


def test_periodic_torsion_uses_row_vector_cell_and_has_cell_gradient() -> None:
    cell = skew_cell()
    fractional = torch.tensor(
        [[0.90, 0.20, 0.20], [0.10, 0.25, 0.25], [0.22, 0.48, 0.32], [0.38, 0.62, 0.57]],
        dtype=torch.double,
    )
    coordinates = fractional @ cell
    torsion = PeriodicTorsion([0, 1, 2, 3])
    live_cell = cell.clone().requires_grad_()
    live_pos = coordinates.clone().requires_grad_()
    baseline = torsion(live_pos, live_cell)
    pos_grad, cell_grad = torch.autograd.grad(baseline, (live_pos, live_cell))
    translated = coordinates.clone()
    translated[3] += cell[1]
    shifted = torsion(translated, cell)
    assert torch.allclose(baseline.detach(), shifted, atol=1e-12, rtol=1e-12)
    assert torch.isfinite(pos_grad).all()
    assert torch.isfinite(cell_grad).all()
    assert torch.count_nonzero(cell_grad).item() > 0


def test_pairwise_distance_mean_runs_on_cpu_with_row_vector_cell() -> None:
    cell = skew_cell()
    fractional = torch.tensor(
        [[0.90, 0.15, 0.20], [0.08, 0.18, 0.23], [0.45, 0.62, 0.71]], dtype=torch.double
    )
    positions = fractional @ cell
    cv = PairwiseDistanceMean()
    live_cell = cell.clone().requires_grad_()
    live_pos = positions.clone().requires_grad_()
    baseline = cv(live_pos, live_cell)
    pos_grad, cell_grad = torch.autograd.grad(baseline, (live_pos, live_cell))
    translated = positions.clone()
    translated[0] += cell[2]
    shifted = cv(translated, cell)
    assert baseline.device.type == "cpu"
    assert torch.allclose(baseline.detach(), shifted, atol=1e-12, rtol=1e-12)
    assert torch.isfinite(pos_grad).all()
    assert torch.isfinite(cell_grad).all()


def test_legacy_adaptive_sigma_is_not_exported() -> None:
    assert not hasattr(base, "AdaptiveSigma")


def test_visual_graph_cvonly_matches_direct_code_and_contract(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-cvonly.pt"
    script = tmp_path / "build_graph.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("cvonly", xyz, pt)
    plan = validate_graph(payload, catalog)
    assert plan["cv_size"] == 1
    assert "configuration" in workflow_markdown(payload, catalog)
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    assert pt.exists()

    inputs = {
        "positions": torch.tensor(structure().positions, dtype=torch.double),
        "cell": torch.tensor(structure().cell.array, dtype=torch.double),
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    }
    direct = torch.jit.script(DirectCoordNum().to(dtype=torch.double).eval())(inputs)
    built = torch.jit.load(str(pt))(inputs)
    assert torch.allclose(built["cv_now"], direct["cv_now"])
    assert torch.count_nonzero(built["bias"]).item() == 0

    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "cvonly", "--cutoff", "2.5", "--cv-size", "1"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["ok"] is True


def test_collect_uses_static_cv_output_dimensions(tmp_path: Path) -> None:
    payload = graph("cvonly", tmp_path / "unused.xyz", tmp_path / "unused.pt")
    cv_node = next(node for node in payload["nodes"] if node["id"] == "cv")
    cv_node["class_name"] = "CellParam6d"
    cv_node["params"] = {"scale": "1.0"}
    payload["nodes"] = [node for node in payload["nodes"] if node["id"] not in {"switch", "reduce"}]
    payload["edges"] = [
        edge
        for edge in payload["edges"]
        if edge["source"]["node"] not in {"switch", "reduce"}
        and edge["target"]["node"] not in {"switch", "reduce", "cv"}
    ]
    payload["edges"].extend(
        [
            {"id": "cell-input", "source": {"node": "input", "port": "cell"}, "target": {"node": "cv", "port": "cell"}},
            {"id": "cell-collect", "source": {"node": "cv", "port": "value"}, "target": {"node": "collect", "port": "value"}},
        ]
    )
    assert validate_graph(payload, build_catalog(ROOT))["cv_size"] == 6


def test_collect_rejects_dynamic_cv_without_reduce(tmp_path: Path) -> None:
    payload = graph("cvonly", tmp_path / "unused.xyz", tmp_path / "unused.pt")
    payload["nodes"] = [node for node in payload["nodes"] if node["id"] != "reduce"]
    payload["edges"] = [
        edge
        for edge in payload["edges"]
        if edge["source"]["node"] != "reduce" and edge["target"]["node"] != "reduce"
    ]
    payload["edges"].append(
        {"id": "dynamic-collect", "source": {"node": "cv", "port": "value"}, "target": {"node": "collect", "port": "value"}}
    )
    with pytest.raises(ValueError, match="dynamic output size"):
        validate_graph(payload, build_catalog(ROOT))


def test_visual_graph_metad_builds_and_validates(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-metad.pt"
    script = tmp_path / "build_metad.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("metad", xyz, pt)
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "bias", "--cutoff", "2.5", "--cv-size", "1", "--history-size", "2"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["mode"] == "bias"


def test_visual_graph_opes_builds_independent_state_abi(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-opes.pt"
    script = tmp_path / "build_opes.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("opes", xyz, pt)
    plan = validate_graph(payload, catalog)
    assert plan["mode"] == "opes"
    rendered = render_workflow_script(payload, catalog, ROOT)
    assert "class Graphopes(OPESProcedure)" in rendered
    assert "cv_traj" not in rendered.split("class Graphopes", 1)[1]
    script.write_text(rendered, encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(pt),
            str(xyz),
            "--mode",
            "opes",
            "--cutoff",
            "2.5",
            "--cv-size",
            "1",
            "--kernel-capacity",
            "32",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(validated.stdout)
    assert result["mode"] == "opes"
    assert result["outputs"]["opes_state_scalars"]["shape"] == [14]


def test_opes_graph_rejects_implicit_dimension_choices(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("opes", xyz, tmp_path / "bad.pt")
    payload["settings"]["opes"]["sigma"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="sigma list"):
        validate_graph(payload, build_catalog(ROOT))


def test_visual_graph_types_filter_preserves_filtered_side_array(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "filter-cvonly.pt"
    script = tmp_path / "build_filter.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("cvonly", xyz, pt, neighbor_name="PCVectorTypesFilter")
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "cvonly", "--cutoff", "2.5", "--cv-size", "1"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["n_edges"] == 2


def test_graph_bundle_writes_portable_yaml_markdown_and_handoff_files(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {
            "task_name": "portable-graph",
            "atoms_path": "structure.extxyz",
            "script_path": "build/custom_builder.py",
            "pt_path": "models/custom-output.pt",
            "gascfg_path": "config/custom-GAScfg.yaml",
            "run_in_path": "config/custom-run.in",
        }
    )
    workspace_root = _resolve_workspace_root(work_root, "calculation-workspace")
    rendered, plan, artifacts = _graph_bundle(payload, ROOT, work_root, workspace_root)
    task_dir = work_root / artifacts["task_dir"]
    workflow_yaml = task_dir / "workflow.yaml"
    workflow_markdown_path = task_dir / "workflow.md"
    assert plan["mode"] == "cvonly"
    assert (work_root / artifacts["script"]).exists()
    assert (work_root / artifacts["gascfg"]).exists()
    assert (work_root / artifacts["run_in"]).read_text(encoding="utf-8").startswith(
        "GASMD ../models/custom-output.pt custom-GAScfg.yaml"
    )
    yaml_text = workflow_yaml.read_text(encoding="utf-8")
    assert "script_path: \"build/custom_builder.py\"" in yaml_text
    assert "pt_path: \"models/custom-output.pt\"" in yaml_text
    assert "# pyGAS workflow" in workflow_markdown_path.read_text(encoding="utf-8")
    assert Path(rendered["settings"]["pt_path"]).parts[-2:] == (
        "models",
        "custom-output.pt",
    )
    assert rendered["settings"]["workspace"] == str(workspace_root)
    loaded = _load_simple_yaml(yaml_text)
    loaded["settings"]["cutoff"] = 4.5  # representative human YAML adjustment
    assert validate_graph(loaded, build_catalog(ROOT))["cv_size"] == 1
    assert _load_simple_yaml("node:\n  params:\n    {}\n") == {"node": {"params": {}}}


def test_workspace_defaults_to_work_root_and_stays_below_it(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    assert DEFAULT_WORK_ROOT == ROOT / "workspace"
    assert _resolve_workspace_root(work_root, None) == work_root
    assert _resolve_workspace_root(work_root, "task-data") == work_root / "task-data"
    try:
        _resolve_workspace_root(work_root, str(tmp_path / "elsewhere"))
    except ValueError as exc:
        assert "inside it" in str(exc)
    else:
        raise AssertionError("Expected a workspace outside work root to be rejected.")


def test_work_root_defaults_to_the_selected_repo_workspace(tmp_path: Path) -> None:
    alternate_repo = tmp_path / "alternate-repo"
    alternate_repo.mkdir()
    assert _resolve_work_root(None, alternate_repo) == alternate_repo / "workspace"


def test_read_path_resolution_does_not_create_missing_parent_directories(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    missing = _safe_abs_or_rel_path(work_root, "missing/workflow.yaml", create_parent=False)
    assert missing == work_root / "missing" / "workflow.yaml"
    assert not (work_root / "missing").exists()


def test_graph_bundle_rejects_task_output_outside_its_workspace(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {"task_name": "bounded-output", "atoms_path": "structure.extxyz", "pt_path": "../outside.pt"}
    )
    try:
        _graph_bundle(payload, ROOT, work_root)
    except ValueError as exc:
        assert "workspace/<task>" in str(exc)
    else:
        raise AssertionError("Expected an output path outside the task workspace to be rejected.")


def test_graph_bundle_rejects_a_task_symlink_outside_workspace(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    workspace_root = _resolve_workspace_root(work_root, "calculation-workspace")
    outside = tmp_path / "outside"
    outside.mkdir()
    task_link = workspace_root / "linked-task"
    try:
        task_link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if not sys.platform.startswith("win"):
            pytest.skip("Creating directory symlinks is not permitted on this platform.")
        junction = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(task_link), str(outside)],
            capture_output=True,
            text=True,
        )
        if junction.returncode != 0:
            pytest.skip("Creating directory symlinks or junctions is not permitted.")

    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {"task_name": "linked-task", "atoms_path": "structure.extxyz"}
    )
    with pytest.raises(ValueError, match="workspace/<task>"):
        _graph_bundle(payload, ROOT, work_root, workspace_root)
    assert not (outside / "workflow.yaml").exists()


def test_graph_editor_flow_controls_are_wired_and_recover_fixed_nodes() -> None:
    graph_html = (ROOT / "tools" / "cv_bias_gui" / "graph.html").read_text(encoding="utf-8")
    for kind in ("input", "reduce", "collect", "output"):
        assert f'data-add="{kind}"' in graph_html
    assert "document.querySelectorAll('[data-add]').forEach" in graph_html
    assert "const fixed=['input','output'].includes(kind);" in graph_html
    assert "node.id=kind" in graph_html


def test_workflow_v2_renders_dual_bundle_without_changing_v1(tmp_path: Path) -> None:
    catalog = build_catalog(ROOT)
    legacy = graph("cvonly", tmp_path / "structure.extxyz", tmp_path / "legacy.pt")
    legacy_script = render_workflow_script(legacy, catalog, ROOT)
    assert "torch.jit.script" in legacy_script
    assert "export_model_bundle" not in legacy_script

    modern = graph("cvonly", tmp_path / "structure.extxyz", tmp_path / "bundle.pt")
    modern["version"] = 2
    modern["settings"].update(
        {
            "artifact_formats": ["torchscript", "aoti"],
            "deployment_backend": "aoti",
            "device_expr": "torch.device('cuda')",
            "pt2_path": str(tmp_path / "bundle.pt2"),
            "manifest_path": str(tmp_path / "bundle.manifest.json"),
            "max_neighbors": 16,
            "max_cv_nums": 32,
        }
    )
    modern_script = render_workflow_script(modern, catalog, ROOT)
    assert "export_model_bundle" in modern_script
    assert "formats=('torchscript', 'aoti')" in modern_script
    assert "deployment_backend='aoti'" in modern_script
    assert "example_inputs =" in modern_script
    assert '"side_array": side_array' in modern_script


def test_graph_editor_exposes_dual_artifact_controls() -> None:
    graph_html = (ROOT / "tools" / "cv_bias_gui" / "graph.html").read_text(
        encoding="utf-8"
    )
    for setting in ("deployment_backend", "pt2_path", "manifest_path"):
        assert f'data-setting="{setting}"' in graph_html
    assert "data-artifact-formats" in graph_html


def test_workflow_v2_rejects_backend_not_in_generated_formats(tmp_path: Path) -> None:
    payload = graph("cvonly", tmp_path / "structure.extxyz", tmp_path / "model.pt")
    payload["version"] = 2
    payload["settings"].update(
        {
            "artifact_formats": ["torchscript"],
            "deployment_backend": "aoti",
        }
    )
    with pytest.raises(ValueError, match="deployment_backend"):
        validate_graph(payload, build_catalog(ROOT))


def test_workflow_v2_requires_one_bundle_stem(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["version"] = 2
    payload["settings"].update(
        {
            "task_name": "bad-stem",
            "atoms_path": "structure.extxyz",
            "device_expr": "torch.device('cuda')",
            "artifact_formats": ["torchscript", "aoti"],
            "deployment_backend": "aoti",
            "pt_path": "simulation/model.pt",
            "pt2_path": "simulation/different.pt2",
            "manifest_path": "simulation/model.manifest.json",
        }
    )
    with pytest.raises(ValueError, match="share one stem"):
        _graph_bundle(payload, ROOT, work_root)


def test_picked_directories_follow_repo_and_workspace_boundaries(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "base").mkdir(parents=True)
    work_root = repo_root / "work"
    work_root.mkdir()
    workspace = work_root / "task-data"
    workspace.mkdir()

    assert _validate_picked_directory("repo_dir", repo_root) == repo_root
    assert _validate_picked_directory("work_root", work_root, repo_dir=str(repo_root)) == work_root
    assert (
        _validate_picked_directory(
            "workspace", workspace, repo_dir=str(repo_root), work_root=str(work_root)
        )
        == workspace
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="workspace must be work root"):
        _validate_picked_directory(
            "workspace", outside, repo_dir=str(repo_root), work_root=str(work_root)
        )


def test_graph_editor_exposes_directory_browse_controls_and_window_panning() -> None:
    graph_html = (ROOT / "tools" / "cv_bias_gui" / "graph.html").read_text(encoding="utf-8")
    for field in ("repo_dir", "work_root", "workspace"):
        assert f'data-browse="{field}"' in graph_html
    assert "'/api/pick-directory'" in graph_html
    assert "workspace.addEventListener('pointermove',move)" in graph_html
    assert "workspace.setPointerCapture?.(pointerId)" in graph_html
    assert "function updateCanvasSize()" in graph_html
    assert "touch-action:none" in graph_html
