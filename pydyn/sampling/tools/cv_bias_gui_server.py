#!/usr/bin/env python3
"""Local visual editor for pyGAS CV/Bias TorchScript workflows.

Run:
    python tools/cv_bias_gui_server.py --port 8765
Then open:
    http://127.0.0.1:8765          # graph editor
    http://127.0.0.1:8765/builder  # legacy form builder
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS
from urllib.parse import parse_qs, urlparse
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
UI_PATH = ROOT / "tools" / "cv_bias_gui" / "index.html"
GRAPH_UI_PATH = ROOT / "tools" / "cv_bias_gui" / "graph.html"
DEFAULT_REPO_ROOT = ROOT
DEFAULT_WORK_ROOT = DEFAULT_REPO_ROOT / "workspace"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT.parents[1] if ROOT.name == "sampling" and ROOT.parent.name == "pydyn" else ROOT))
from pydyn.sampling.tools.graph_workflow import normalized_graph, render_workflow_script, validate_graph, workflow_markdown


EXCLUDED_CV = {"CV", "SwitchBaseCV"}
EXCLUDED_BIAS = {"Bias"}
EXCLUDED_SWITCH = {"GASSwitch"}
EXCLUDED_NEIGHBOR = set()


FORWARD_ARG_MAP = {
    "pcvector": "pcvector",
    "side_vector": "pcvector",
    "side_array": "filtered_side_array",
    "pos": "pos",
    "positions": "pos",
    "coords": "pos",
    "cell": "cell",
    "lattice": "cell",
    "edge_index": "filtered_side_array",
}

# Static CV output dimensions used by the graph compiler. ``None`` means that
# the class returns an atom-/edge-dependent tensor and must be reduced (or have
# an explicit positive ``output_size`` recorded on the graph node) before it is
# collected into the fixed-length GPUMD ABI vector.
CV_OUTPUT_SIZES: dict[str, int | None] = {
    "CellParam6d": 6,
    "CoordNum": None,
    "EnvSim": None,
    "GeoCenter": 3,
    "GroupVector": None,
    "NEPDescriptor3b": None,
    "NEPDescriptor3bOptimized": None,
    "PairEntropy": 1,
    "PairwiseDistanceMean": 1,
    "PeriodicTorsion": 1,
    "Q4": None,
    "Q6": None,
    "Tetrahedral": None,
    "Torsion": 1,
    "Volume": 1,
    "ZoneSelect": None,
}


def _extract_params(source: str, init_func: ast.FunctionDef) -> list[dict[str, Any]]:
    args = [a for a in init_func.args.args if a.arg != "self"]
    arg_names = [a.arg for a in args]
    defaults = init_func.args.defaults
    no_default = len(arg_names) - len(defaults)
    default_map: dict[str, str] = {}
    for i, default_node in enumerate(defaults):
        name = arg_names[no_default + i]
        seg = ast.get_source_segment(source, default_node)
        default_map[name] = seg if seg else ""
    params = []
    for a in args:
        name = a.arg
        ann = ast.get_source_segment(source, a.annotation) if a.annotation else ""
        ann = ann or ""
        is_module_param = (
            name in {"switch_func", "cv"}
            or "Module" in ann
            or ann.endswith("CV")
        )
        type_hint = "expr"
        ann_lower = ann.lower()
        dflt = default_map.get(name, "").strip()
        if name == "n_atoms":
            type_hint = "int"
        elif "tensor" in ann_lower:
            type_hint = "tensor"
        elif "int" in ann_lower or "long" in ann_lower:
            type_hint = "int"
        elif "float" in ann_lower or "double" in ann_lower:
            type_hint = "float"
        elif dflt.startswith("torch.tensor"):
            type_hint = "tensor"
        elif re.fullmatch(r"[-+]?\d+", dflt):
            type_hint = "int"
        elif re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", dflt):
            type_hint = "float"

        params.append(
            {
                "name": name,
                "default": default_map.get(name, ""),
                "required": name not in default_map,
                "annotation": ann,
                "is_module_param": is_module_param,
                "type_hint": type_hint,
            }
        )
    return params


def _extract_forward_args(forward_func: ast.FunctionDef | None) -> list[str]:
    if not forward_func:
        return []
    return [a.arg for a in forward_func.args.args if a.arg != "self"]


def _extract_config_sections(source: str, from_dict_func: ast.FunctionDef | None) -> list[str]:
    if not from_dict_func:
        return []
    seg = ast.get_source_segment(source, from_dict_func) or ""
    sections = sorted(set(re.findall(r'dicts\["([^"]+)"\]', seg)))
    return [s for s in sections if s not in {"Settings", "Info"}]


def _scan_module(
    repo_root: Path,
    rel_path: str,
    kind: str,
    excluded: set[str],
) -> list[dict[str, Any]]:
    full_path = repo_root / rel_path
    source = full_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    items: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if node.name in excluded:
            continue

        init_func: ast.FunctionDef | None = None
        forward_func: ast.FunctionDef | None = None
        from_dict_func: ast.FunctionDef | None = None
        for body_node in node.body:
            if isinstance(body_node, ast.FunctionDef) and body_node.name == "__init__":
                init_func = body_node
            elif isinstance(body_node, ast.FunctionDef) and body_node.name == "forward":
                forward_func = body_node
            elif isinstance(body_node, ast.FunctionDef) and body_node.name == "from_dict":
                from_dict_func = body_node
        if not init_func:
            continue

        params = _extract_params(source, init_func)
        forward_args = _extract_forward_args(forward_func)
        config_sections = _extract_config_sections(source, from_dict_func)
        unknown_forward_args = [x for x in forward_args if x not in FORWARD_ARG_MAP]
        entry = {
                "kind": kind,
                "name": node.name,
                "params": params,
                "forward_args": forward_args,
                "from_dict_sections": config_sections,
                "requires_switch": any(p["name"] == "switch_func" for p in params),
                "supports_pipeline": bool(forward_args),
                "unknown_forward_args": unknown_forward_args,
            }
        if kind == "cv":
            entry["output_size"] = CV_OUTPUT_SIZES.get(node.name)
        items.append(entry)
    items.sort(key=lambda x: x["name"])
    return items


def build_catalog(repo_root: Path) -> dict[str, Any]:
    cv = _scan_module(repo_root, "base/colvar.py", "cv", EXCLUDED_CV)
    bias = _scan_module(repo_root, "base/bias.py", "bias", EXCLUDED_BIAS)
    switch = _scan_module(repo_root, "base/switch.py", "switch", EXCLUDED_SWITCH)
    neighbor = _scan_module(repo_root, "base/neighbor.py", "neighbor", EXCLUDED_NEIGHBOR)

    cv = [
        x
        for x in cv
        if x["supports_pipeline"]
        and all(arg in FORWARD_ARG_MAP for arg in x["forward_args"])
    ]
    bias = [
        x
        for x in bias
        if x["forward_args"] in (["cv", "cv_traj"], ["cv", "cv_traj", "bias_traj"])
    ]
    switch = [x for x in switch if x["supports_pipeline"]]
    neighbor = [
        x
        for x in neighbor
        if x["supports_pipeline"]
        and x["forward_args"] == ["pos", "cell", "side_array"]
    ]
    return {"cv": cv, "bias": bias, "switch": switch, "neighbor": neighbor}


def _resolve_repo_root(value: str | None) -> Path:
    candidate = (Path(value).expanduser().resolve() if value else DEFAULT_REPO_ROOT.resolve())
    if not (candidate / "base").exists():
        raise ValueError(f"Invalid repo_dir (missing base/): {candidate}")
    return candidate


def _resolve_work_root(value: str | None, repo_root: Path | None = None) -> Path:
    """Resolve a writable root, defaulting to the selected repository workspace."""

    default_root = repo_root.resolve() / "workspace" if repo_root else DEFAULT_WORK_ROOT.resolve()
    candidate = Path(value).expanduser().resolve() if value else default_root.resolve()
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _resolve_workspace_root(work_root: Path, value: str | None) -> Path:
    """Resolve the task container under the selected work root.

    A relative workspace is interpreted below ``work_root``.  Users can choose
    any absolute location by changing work_root first; keeping workspace inside
    it prevents graph configuration from writing task artifacts elsewhere.
    """

    root = work_root.resolve()
    raw = (value or "").strip()
    candidate = root if not raw else (Path(raw).expanduser() if Path(raw).is_absolute() else root / raw)
    workspace = candidate.resolve()
    if workspace != root and root not in workspace.parents:
        raise ValueError("workspace must be work root or a directory inside it.")
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _directory_picker_start(value: str | None) -> Path:
    """Choose an existing directory to focus when opening the native picker."""

    raw = (value or "").strip()
    candidate = (Path(raw).expanduser() if raw else DEFAULT_WORK_ROOT).resolve()
    while not candidate.is_dir() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate if candidate.is_dir() else DEFAULT_REPO_ROOT.resolve()


def _pick_directory(initial_dir: str | None, title: str) -> Path | None:
    """Show Windows' native directory picker in the local GUI process."""

    if not sys.platform.startswith("win"):
        raise RuntimeError("The native folder browser is currently available on Windows only.")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The installed Python runtime does not include tkinter.") from exc

    root: Any | None = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        selected = filedialog.askdirectory(
            parent=root,
            initialdir=str(_directory_picker_start(initial_dir)),
            title=title or "Select a folder",
            mustexist=True,
        )
    except tk.TclError as exc:
        raise RuntimeError(f"Could not open the native folder browser: {exc}") from exc
    finally:
        if root is not None:
            root.destroy()
    return Path(selected).resolve() if selected else None


def _validate_picked_directory(
    field: str,
    selected: Path,
    *,
    repo_dir: str | None = None,
    work_root: str | None = None,
) -> Path:
    """Apply the same directory boundaries to picker results as typed values."""

    candidate = selected.expanduser().resolve()
    if not candidate.is_dir():
        raise ValueError(f"Selected folder does not exist: {candidate}")
    if field == "repo_dir":
        return _resolve_repo_root(str(candidate))
    if field == "work_root":
        return candidate
    if field == "workspace":
        repo_root = _resolve_repo_root((repo_dir or "").strip() or None)
        root = _resolve_work_root((work_root or "").strip() or None, repo_root)
        if candidate != root and root not in candidate.parents:
            raise ValueError("workspace must be work root or a directory inside it.")
        return candidate
    raise ValueError(f"Unsupported directory field: {field}")


def _safe_rel_write_path(work_root: Path, rel_path: str) -> Path:
    cleaned = rel_path.strip()
    if not cleaned:
        raise ValueError("Empty output path.")
    target = (work_root / cleaned).resolve()
    if work_root != target and work_root not in target.parents:
        raise ValueError("Output path must stay inside work root.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _safe_abs_or_rel_path(
    work_root: Path, path_str: str, *, create_parent: bool = True
) -> Path:
    """Resolve an absolute or work-root-relative path without escaping the root."""

    raw = (path_str or "").strip()
    if not raw:
        raise ValueError("Path cannot be empty.")
    p = Path(raw)
    target = (p if p.is_absolute() else (work_root / p)).resolve()
    if work_root != target and work_root not in target.parents:
        raise ValueError("Path must stay inside work root.")
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _safe_task_name(value: str) -> str:
    task = re.sub(r"[^0-9a-zA-Z_-]+", "-", value.strip()).strip("-_")
    return task or "cv-workflow"


def _relative_to_work_root(path: Path, work_root: Path) -> str:
    resolved = path.resolve()
    root = work_root.resolve()
    return str(resolved.relative_to(root)) if (resolved == root or root in resolved.parents) else str(resolved)


def _task_artifact_path(task_dir: Path, requested_path: Any, default_path: str) -> tuple[Path, str]:
    """Resolve a portable output path while keeping it in one task workspace."""

    raw = str(requested_path or "").strip() or default_path
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError("Task output paths must be relative to workspace/<task>.")
    root = task_dir.resolve()
    target = (root / candidate).resolve()
    if target == root or root not in target.parents:
        raise ValueError("Task output paths must stay inside workspace/<task>.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target, candidate.as_posix()


def _resolve_task_dir(workspace_root: Path, task_name: str) -> Path:
    """Create and verify one task directory without following an external link."""

    workspace = workspace_root.resolve()
    candidate = workspace / _safe_task_name(task_name)
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except FileExistsError as exc:
        raise ValueError(f"Cannot create task directory: {candidate}") from exc
    task_dir = candidate.resolve()
    if task_dir == workspace or workspace not in task_dir.parents:
        raise ValueError("Task directory must stay inside workspace/<task>.")
    return task_dir


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return str(value)
    # JSON quoted strings are valid YAML scalars and safely preserve expressions.
    return json.dumps(str(value), ensure_ascii=False)


def _yaml_dump(value: Any, indent: int = 0) -> str:
    """Minimal dependency-free YAML writer for graph plain-data structures."""

    pad = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            label = str(key) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", str(key)) else _yaml_scalar(key)
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}{label}:")
                lines.append(_yaml_dump(item, indent + 2))
            else:
                lines.append(f"{pad}{label}: {_yaml_scalar(item)}")
        return "\n".join(lines) if lines else f"{pad}{{}}"
    if isinstance(value, list):
        if not value:
            return f"{pad}[]"
        lines = []
        for item in value:
            if isinstance(item, dict):
                if not item:
                    lines.append(f"{pad}- {{}}")
                    continue
                first, *rest = item.items()
                key, val = first
                label = str(key) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", str(key)) else _yaml_scalar(key)
                if isinstance(val, (dict, list)):
                    lines.append(f"{pad}- {label}:")
                    lines.append(_yaml_dump(val, indent + 4))
                else:
                    lines.append(f"{pad}- {label}: {_yaml_scalar(val)}")
                for nested_key, nested_value in rest:
                    nested_label = str(nested_key) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", str(nested_key)) else _yaml_scalar(nested_key)
                    if isinstance(nested_value, (dict, list)):
                        lines.append(f"{pad}  {nested_label}:")
                        lines.append(_yaml_dump(nested_value, indent + 4))
                    else:
                        lines.append(f"{pad}  {nested_label}: {_yaml_scalar(nested_value)}")
            elif isinstance(item, list):
                lines.append(f"{pad}-")
                lines.append(_yaml_dump(item, indent + 2))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_yaml_scalar(value)}"


def _yaml_value(text: str) -> Any:
    raw = text.strip()
    if raw in {"null", "true", "false", "[]", "{}"} or raw.startswith(('"', "'", "[", "{")):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            if raw.startswith("'") and raw.endswith("'"):
                return raw[1:-1]
            raise ValueError(f"Unsupported YAML scalar: {raw}")
    if re.fullmatch(r"[-+]?\d+", raw):
        return int(raw)
    if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", raw):
        return float(raw)
    return raw


def _load_simple_yaml(text: str) -> dict[str, Any]:
    """Read the subset emitted by :func:`_yaml_dump` without a PyYAML runtime.

    Scalars may be edited as ordinary YAML words/numbers or JSON-quoted
    expressions.  This deliberately rejects advanced YAML features instead of
    silently changing scientific parameters through aliases or type tags.
    """

    lines = [line.rstrip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("workflow.yaml is empty.")

    def indentation(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def mapping(start: int, indent: int, initial: dict[str, Any] | None = None) -> tuple[dict[str, Any], int]:
        output = dict(initial or {})
        current = start
        while current < len(lines):
            line = lines[current]
            if indentation(line) != indent or line.lstrip().startswith("- "):
                break
            stripped = line.strip()
            if ":" not in stripped:
                raise ValueError(f"Expected key/value YAML line: {line}")
            key, raw_value = stripped.split(":", 1)
            key = key.strip().strip('"')
            raw_value = raw_value.strip()
            current += 1
            if raw_value:
                output[key] = _yaml_value(raw_value)
            elif current < len(lines) and indentation(lines[current]) > indent:
                output[key], current = block(current, indentation(lines[current]))
            else:
                output[key] = {}
        return output, current

    def sequence(start: int, indent: int) -> tuple[list[Any], int]:
        output: list[Any] = []
        current = start
        while current < len(lines) and indentation(lines[current]) == indent and lines[current].lstrip().startswith("- "):
            content = lines[current].strip()[2:].strip()
            current += 1
            if not content:
                if current >= len(lines) or indentation(lines[current]) <= indent:
                    output.append(None)
                else:
                    value, current = block(current, indentation(lines[current]))
                    output.append(value)
                continue
            if ":" not in content:
                output.append(_yaml_value(content))
                continue
            key, raw_value = content.split(":", 1)
            item: dict[str, Any] = {}
            raw_value = raw_value.strip()
            if raw_value:
                item[key.strip()] = _yaml_value(raw_value)
            elif current < len(lines) and indentation(lines[current]) > indent + 2:
                item[key.strip()], current = block(current, indentation(lines[current]))
            else:
                item[key.strip()] = {}
            item, current = mapping(current, indent + 2, item)
            output.append(item)
        return output, current

    def block(start: int, indent: int) -> tuple[Any, int]:
        literal = lines[start].strip()
        if literal in {"{}", "[]"}:
            return _yaml_value(literal), start + 1
        if lines[start].lstrip().startswith("- "):
            return sequence(start, indent)
        return mapping(start, indent)

    payload, end = block(0, indentation(lines[0]))
    if end != len(lines) or not isinstance(payload, dict):
        raise ValueError("Unsupported workflow.yaml structure.")
    return payload


def _graph_bundle(
    graph_payload: dict[str, Any],
    repo_root: Path,
    work_root: Path,
    workspace_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Persist the canonical graph and handoff files under workspace/<task>."""

    graph = normalized_graph(graph_payload)
    settings = graph.setdefault("settings", {})
    workspace_root = _resolve_workspace_root(work_root, str(workspace_root) if workspace_root else None)
    task_dir = _resolve_task_dir(workspace_root, str(settings.get("task_name", "cv-workflow")))
    atoms_path = _safe_abs_or_rel_path(
        work_root, str(settings.get("atoms_path", "")), create_parent=False
    )
    if not atoms_path.exists():
        raise ValueError(f"Structure not found: {atoms_path}")
    cutoff = float(settings.get("cutoff", 6.0))
    max_neighbors = int(settings.get("max_neighbors", 512))
    if cutoff <= 0 or max_neighbors <= 0:
        raise ValueError("cutoff and max_neighbors must be positive.")

    script_path, script_rel = _task_artifact_path(
        task_dir, settings.get("script_path"), "simulation/build_model.py"
    )
    pt_path, pt_rel = _task_artifact_path(
        task_dir, settings.get("pt_path"), "simulation/GASCVModel.pt"
    )
    pt2_path, pt2_rel = _task_artifact_path(
        task_dir, settings.get("pt2_path"), "simulation/GASCVModel.pt2"
    )
    manifest_path, manifest_rel = _task_artifact_path(
        task_dir,
        settings.get("manifest_path"),
        "simulation/GASCVModel.manifest.json",
    )
    if int(graph.get("version", 1)) >= 2:
        if pt_path.suffix != ".pt":
            raise ValueError("Workflow v2 TorchScript output must end in .pt.")
        expected_pt2 = pt_path.with_suffix(".pt2")
        expected_manifest = pt_path.with_suffix(".manifest.json")
        if pt2_path != expected_pt2 or manifest_path != expected_manifest:
            raise ValueError(
                "Workflow v2 bundle outputs must share one stem: MODEL.pt, "
                "MODEL.pt2, and MODEL.manifest.json."
            )
    gascfg_path, gascfg_rel = _task_artifact_path(
        task_dir, settings.get("gascfg_path"), "simulation/GAScfg.yaml"
    )
    runin_path, runin_rel = _task_artifact_path(
        task_dir, settings.get("run_in_path"), "simulation/run.in.snippet"
    )
    yaml_path, _ = _task_artifact_path(task_dir, "workflow.yaml", "workflow.yaml")
    markdown_path, _ = _task_artifact_path(task_dir, "workflow.md", "workflow.md")

    # Persist portable task-relative targets.  The rendered script receives
    # resolved local paths separately, so collaborators do not inherit a
    # machine-specific absolute output path in the canonical workflow file.
    settings.update(
        {
            "work_root": str(work_root.resolve()),
            "workspace": str(workspace_root),
            "script_path": script_rel,
            "pt_path": pt_rel,
            "pt2_path": pt2_rel,
            "manifest_path": manifest_rel,
            "gascfg_path": gascfg_rel,
            "run_in_path": runin_rel,
            "workflow_path": _relative_to_work_root(yaml_path, work_root),
        }
    )

    render_graph = normalized_graph(graph)
    render_settings = render_graph.setdefault("settings", {})
    render_settings["atoms_path"] = str(atoms_path)
    render_settings["pt_path"] = str(pt_path)
    render_settings["pt2_path"] = str(pt2_path)
    render_settings["manifest_path"] = str(manifest_path)
    catalog = build_catalog(repo_root)
    plan = validate_graph(render_graph, catalog)
    script_path.write_text(render_workflow_script(render_graph, catalog, repo_root), encoding="utf-8")
    yaml_path.write_text(_yaml_dump(graph) + "\n", encoding="utf-8")
    markdown_path.write_text(workflow_markdown(graph, catalog), encoding="utf-8")

    cfg_script = repo_root / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "write_gascfg.py"
    deployment_backend = str(settings.get("deployment_backend", "torchscript"))
    deployment_path = pt2_path if deployment_backend == "aoti" else pt_path
    model_ref = os.path.relpath(deployment_path, start=gascfg_path.parent).replace("\\", "/")
    cfg_cmd = [
        sys.executable,
        str(cfg_script),
        str(atoms_path),
        str(gascfg_path),
        "--mode",
        plan["mode"] if plan["mode"] in {"cvonly", "opes"} else "bias",
        "--model",
        model_ref,
        "--cv-size",
        str(plan["cv_size"]),
        "--neighbor-rc",
        str(cutoff),
        "--max-neighbors",
        str(max_neighbors),
        "--max-cv-nums",
        str(int(settings.get("max_cv_nums", settings.get("history_size", 2)))),
        "--overwrite",
    ]
    if plan["mode"] == "opes":
        cfg_cmd.extend(
            [
                "--opes-max-kernels",
                str(int(settings.get("opes_kernel_capacity", 4096))),
            ]
        )
    cfg_proc = subprocess.run(cfg_cmd, cwd=str(work_root), capture_output=True, text=True, timeout=120)
    if cfg_proc.returncode != 0:
        raise RuntimeError(f"Could not create GAScfg.yaml: {cfg_proc.stderr.strip() or cfg_proc.stdout.strip()}")
    cfg_data = json.loads(cfg_proc.stdout)
    runin_path.write_text(str(cfg_data["run_in"]) + "\n", encoding="utf-8")
    artifacts = {
        "task_dir": _relative_to_work_root(task_dir, work_root),
        "workspace": _relative_to_work_root(workspace_root, work_root),
        "workflow_yaml": _relative_to_work_root(yaml_path, work_root),
        "workflow_markdown": _relative_to_work_root(markdown_path, work_root),
        "script": _relative_to_work_root(script_path, work_root),
        "pt": _relative_to_work_root(pt_path, work_root),
        "pt2": _relative_to_work_root(pt2_path, work_root),
        "manifest": _relative_to_work_root(manifest_path, work_root),
        "deployment_backend": deployment_backend,
        "gascfg": _relative_to_work_root(gascfg_path, work_root),
        "run_in": _relative_to_work_root(runin_path, work_root),
        "structure": _relative_to_work_root(atoms_path, work_root),
    }
    return render_graph, plan, artifacts


def _open_folder(folder: Path) -> None:
    folder = folder.resolve()
    if not folder.exists():
        raise ValueError(f"Folder not found: {folder}")

    # WSL: open in Windows Explorer for best UX.
    if os.environ.get("WSL_DISTRO_NAME"):
        if shutil.which("wslpath") and shutil.which("explorer.exe"):
            win_path = subprocess.run(
                ["wslpath", "-w", str(folder)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.Popen(["explorer.exe", win_path])
            return
        if shutil.which("explorer.exe"):
            subprocess.Popen(["explorer.exe", str(folder)])
            return

    if sys.platform.startswith("win"):
        os.startfile(str(folder))  # type: ignore[attr-defined]
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
        return
    if shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(folder)])
        return
    raise RuntimeError("No supported folder opener found (explorer/open/xdg-open).")


def _auto_name_from_atoms_path(atoms_path_str: str) -> str:
    name = Path(atoms_path_str).name
    stem = Path(name).stem if name else "structure"
    stem = re.sub(r"[^0-9a-zA-Z._-]+", "-", stem).strip("-_.")
    if not stem:
        stem = "structure"
    date_tag = datetime.now().strftime("%Y%m%d")
    return f"{stem.lower()}-{date_tag}"


def _safe_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^0-9a-zA-Z._-]+", "_", base)
    if not base:
        base = "uploaded.xyz"
    if "." not in base:
        base = f"{base}.xyz"
    return base


def _parse_xyz_n_atoms(text: str) -> int:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("XYZ file is empty.")
    try:
        n_atoms = int(lines[0].split()[0])
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Cannot parse atom count from first line of XYZ file.") from exc
    if n_atoms <= 0:
        raise ValueError("Invalid atom count in XYZ file.")
    return n_atoms


def _parse_xyz_atomic_numbers_and_bonds(text: str) -> tuple[list[int], list[list[int]]]:
    raw_lines = text.splitlines()
    if not raw_lines:
        raise ValueError("XYZ file is empty.")
    try:
        n_atoms = int(raw_lines[0].strip().split()[0])
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Cannot parse atom count from first line of XYZ file.") from exc
    if n_atoms <= 0:
        raise ValueError("Invalid atom count in XYZ file.")
    if len(raw_lines) < n_atoms + 2:
        raise ValueError("XYZ file has fewer coordinate lines than declared atom count.")

    atom_numbers: list[int] = []
    for i in range(n_atoms):
        toks = raw_lines[i + 2].strip().split()
        if not toks:
            raise ValueError(f"Empty coordinate line at row {i + 3}.")
        sym = toks[0]
        if sym.isdigit():
            z = int(sym)
        else:
            key = sym[0].upper() + sym[1:].lower()
            z = ASE_ATOMIC_NUMBERS.get(key, 0)
        if z <= 0:
            raise ValueError(f"Unknown element symbol in XYZ: {sym}")
        atom_numbers.append(int(z))

    uniq: list[int] = []
    for z in atom_numbers:
        if z not in uniq:
            uniq.append(z)

    pairs = [[a, b] for a in uniq for b in uniq]
    return atom_numbers, pairs


def _save_uploaded_xyz(work_root: Path, filename: str, text: str) -> str:
    upload_dir = work_root / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(filename)
    target = upload_dir / safe
    stem, suffix = target.stem, target.suffix
    idx = 1
    while target.exists():
        target = upload_dir / f"{stem}_{idx}{suffix}"
        idx += 1
    target.write_text(text, encoding="utf-8")
    return str(target.relative_to(work_root))


def _expr(payload: dict[str, Any], key: str, default: str) -> str:
    v = str(payload.get(key, "")).strip()
    return v if v else default


def _dtype_expr(text: str) -> str:
    lower = text.strip().lower()
    if lower in {"", "none", "null", "false", "off"}:
        return "None"
    if lower in {"float32", "float", "torch.float32", "torch.float"}:
        return "torch.float32"
    if lower in {"float64", "double", "torch.float64", "torch.double"}:
        return "torch.float64"
    return text


def _indent(block: str, level: int = 1) -> str:
    pad = "    " * level
    return "\n".join((pad + line if line else "") for line in block.splitlines())


def _safe_ident(name: str, default: str = "item") -> str:
    ident = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name).strip())
    ident = ident.strip("_")
    if not ident:
        ident = default
    if ident[0].isdigit():
        ident = f"m_{ident}"
    return ident


def _is_list_or_tuple_literal(expr: str) -> bool:
    try:
        obj = ast.literal_eval(expr)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(obj, (list, tuple))


def _parse_plain_number_csv(text: str) -> list[float | int] | None:
    parts = [x.strip() for x in text.split(",")]
    if not parts or any(p == "" for p in parts):
        return None
    out: list[float | int] = []
    for p in parts:
        if re.fullmatch(r"[-+]?\d+", p):
            out.append(int(p))
            continue
        if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", p):
            out.append(float(p))
            continue
        return None
    return out


def _auto_cast_user_expr(raw: str, param: dict[str, Any], entry_kind: str) -> str:
    text = raw.strip()
    lower = text.lower()
    if lower.startswith("torch.tensor(") or "torch.from_numpy(" in lower:
        return text

    wants_tensor = param.get("type_hint") == "tensor" or "tensor" in str(param.get("annotation", "")).lower()

    # Bias convenience: allow inputs like "1" or "1,1" for tensor-like params.
    if entry_kind == "bias" and wants_tensor and not any(ch in text for ch in "[]()"):
        nums = _parse_plain_number_csv(text)
        if nums is not None:
            return f"torch.tensor({nums})"

    if _is_list_or_tuple_literal(text) and (wants_tensor or entry_kind in {"bias", "neighbor"}):
        return f"torch.tensor({text})"
    return text


def _param_expr(
    entry: dict[str, Any],
    values: dict[str, str],
    alias: str = "",
    param_refs: dict[str, str] | None = None,
    known_module_attrs: dict[str, str] | None = None,
    inline_switch_expr: str = "",
) -> list[str]:
    param_refs = param_refs or {}
    known_module_attrs = known_module_attrs or {}
    lines: list[str] = []
    for param in entry["params"]:
        pname = param["name"]
        pref = str(param_refs.get(pname, "")).strip()
        if pref:
            ref_attr = known_module_attrs.get(pref)
            if not ref_attr:
                raise ValueError(
                    f"Unknown module reference '{pref}' for parameter '{pname}'. "
                    "Please define referenced modules first."
                )
            pval = f"self.{ref_attr}"
        elif pname == "n_atoms":
            pval = "n_atoms"
        elif pname == "switch_func" and inline_switch_expr:
            pval = inline_switch_expr
        elif pname == "numbers":
            raw = str(values.get(pname, "")).strip()
            pval = raw if raw else "self.atomic_numbers"
        elif pname == "bonds":
            raw = str(values.get(pname, "")).strip()
            raw = raw if raw else "[[8, 8]]"
            pval = _auto_cast_user_expr(raw, param, entry.get("kind", ""))
        elif pname == "atomic_types":
            raw = str(values.get(pname, "")).strip()
            pval = raw if raw else "self.atomic_numbers"
        else:
            raw = str(values.get(pname, "")).strip()
            if raw:
                pval = _auto_cast_user_expr(raw, param, entry.get("kind", ""))
            else:
                pval = param["default"] if param["default"] else "None"
        lines.append(f"{pname}={pval}")
    return lines


def _reduce_expr(src_expr: str, reducer: str) -> str:
    r = (reducer or "none").strip().lower()
    if r == "mean":
        return f"{src_expr}.reshape(-1).mean().unsqueeze(0)"
    if r == "sum":
        return f"{src_expr}.reshape(-1).sum().unsqueeze(0)"
    if r == "first":
        return f"{src_expr}.reshape(-1)[:1]"
    return f"{src_expr}.reshape(-1)"


def _normalize_cv_columns(payload: dict[str, Any]) -> list[dict[str, Any]]:
    cols = payload.get("cv_columns", [])
    if cols:
        return cols

    # Backward compatibility with old `cvs` payload.
    legacy = payload.get("cvs", [])
    converted: list[dict[str, Any]] = []
    for i, cv_item in enumerate(legacy):
        converted.append(
            {
                "alias": cv_item.get("alias", f"cv{i + 1}"),
                "stages": [
                    {
                        "kind": "cv",
                        "name": cv_item.get("name", ""),
                        "input_mode": "base",
                        "reducer": cv_item.get("reducer", "mean"),
                        "params": cv_item.get("params", {}),
                        "param_refs": cv_item.get("param_refs", {}),
                        "switch": cv_item.get("switch", {}),
                    }
                ],
            }
        )
    return converted


def generate_script(payload: dict[str, Any], catalog: dict[str, Any], repo_root: Path) -> str:
    cv_map = {x["name"]: x for x in catalog["cv"]}
    bias_map = {x["name"]: x for x in catalog["bias"]}
    switch_map = {x["name"]: x for x in catalog["switch"]}
    neighbor_map = {x["name"]: x for x in catalog["neighbor"]}

    settings = payload.get("settings", {})
    info = payload.get("info", {})
    neighbor = payload.get("neighbor", {})
    cv_columns = _normalize_cv_columns(payload)
    biases = payload.get("biases", [])
    modules = payload.get("modules", [])
    bias_settings = payload.get("bias_settings", {})

    class_name = _expr(settings, "class_name", "AutoGeneratedMetaD")
    atoms_path = _expr(settings, "atoms_path", "test/other-source/sample0.xyz")
    pt_path = _expr(settings, "pt_path", "generated-model.pt")
    use_relative_paths = str(settings.get("use_relative_paths", "")).strip().lower() in {"1", "true", "yes", "on"}
    dtype_expr = _expr(settings, "dtype_expr", "torch.double")
    device_expr = _expr(settings, "device_expr", "torch.device('cpu')")
    cv_internal_dtype_expr = _dtype_expr(
        _expr(settings, "cv_internal_dtype_expr", _expr(settings, "cv_internal_dtype", "None"))
    )
    generate_test = str(settings.get("generate_test", "")).strip().lower() in {"1", "true", "yes", "on"}
    test_saved_cv_nums_expr = _expr(settings, "test_saved_cv_nums", "5")

    atomic_numbers_expr = _expr(
        info,
        "atomic_numbers_expr",
        "torch.from_numpy(atoms.get_atomic_numbers())",
    )

    if not cv_columns:
        raise ValueError("At least one CV column must be selected.")
    if not biases:
        raise ValueError("At least one bias must be selected.")

    neighbor_name = neighbor.get("name")
    if not neighbor_name or neighbor_name not in neighbor_map:
        raise ValueError("Neighbor class is required.")
    neighbor_entry = neighbor_map[neighbor_name]

    procedure = "MetaDProcedure"
    for b in biases:
        bname = b.get("name", "")
        entry = bias_map.get(bname)
        if not entry:
            raise ValueError(f"Unknown bias class: {bname}")
        if "bias_traj" in entry["forward_args"]:
            procedure = "WTMetaDProcedure"
            break

    cv_dim_expr = _expr(bias_settings, "cv_dim", str(len(cv_columns)))
    if not cv_dim_expr:
        cv_dim_expr = str(len(cv_columns))

    module_init_lines: list[str] = []
    module_attr_map: dict[str, str] = {}
    used_attrs: set[str] = set()
    for i, module in enumerate(modules):
        ref_name = str(module.get("name", "")).strip()
        if not ref_name:
            raise ValueError(f"Module #{i + 1} missing reference name.")
        if ref_name in module_attr_map:
            raise ValueError(f"Duplicate module reference name: {ref_name}")

        module_class_name = str(module.get("class_name", "")).strip()
        kind = str(module.get("kind", "")).strip()
        if kind not in {"cv", "switch"}:
            raise ValueError(f"Module '{ref_name}' has invalid kind: {kind}")
        if kind == "cv":
            entry = cv_map.get(module_class_name)
        else:
            entry = switch_map.get(module_class_name)
        if not entry:
            raise ValueError(f"Module '{ref_name}' uses unknown class: {module_class_name}")

        attr = _safe_ident(ref_name, default=f"module{i + 1}")
        if attr in used_attrs:
            raise ValueError(f"Module attr collision for reference '{ref_name}'.")

        param_values = module.get("params", {})
        param_refs = module.get("param_refs", {})
        args = _param_expr(
            entry,
            param_values,
            alias=attr,
            param_refs=param_refs,
            known_module_attrs=module_attr_map,
        )
        used_attrs.add(attr)
        module_attr_map[ref_name] = attr
        module_init_lines.append(f"self.{attr} = {module_class_name}({', '.join(args)})")

    cv_init_lines: list[str] = []
    cv_eval_lines: list[str] = []
    cv_stack_refs: list[str] = []
    for col_idx, col in enumerate(cv_columns):
        col_alias = _safe_ident(col.get("alias") or f"cv_col{col_idx + 1}", default=f"cv_col{col_idx + 1}")
        stages = col.get("stages", [])
        if not stages:
            raise ValueError(f"CV column '{col_alias}' has no stages.")

        prev_value_var = ""
        for stage_idx, stage in enumerate(stages):
            stage_kind = str(stage.get("kind", "cv")).strip()
            stage_name = str(stage.get("name", "")).strip()
            input_mode = str(stage.get("input_mode", "prev" if stage_idx > 0 else "base")).strip().lower()
            reducer = str(stage.get("reducer", "none")).strip().lower()

            stage_alias = _safe_ident(
                stage.get("alias") or f"{col_alias}_s{stage_idx + 1}",
                default=f"{col_alias}_s{stage_idx + 1}",
            )
            if stage_alias in used_attrs:
                raise ValueError(f"Alias collision: {stage_alias}. Please use unique names.")
            used_attrs.add(stage_alias)

            stage_entry: dict[str, Any] | None = None
            module_attr: str | None = None
            module_forward_args: list[str] = []
            if stage_kind == "cv":
                stage_entry = cv_map.get(stage_name)
                if not stage_entry:
                    raise ValueError(f"Unknown CV class in column '{col_alias}': {stage_name}")

                param_values = stage.get("params", {})
                param_refs = stage.get("param_refs", {})
                inline_switch_expr = ""
                if stage_entry["requires_switch"] and not str(param_refs.get("switch_func", "")).strip():
                    sw = stage.get("switch", {})
                    sw_name = sw.get("name", "")
                    if sw_name not in switch_map:
                        raise ValueError(f"CV {stage_name} requires a switch class.")
                    sw_entry = switch_map[sw_name]
                    sw_attr = f"{stage_alias}_switch"
                    sw_args = _param_expr(sw_entry, sw.get("params", {}))
                    cv_init_lines.append(f"self.{sw_attr} = {sw_name}({', '.join(sw_args)})")
                    inline_switch_expr = f"self.{sw_attr}"

                cv_args = _param_expr(
                    stage_entry,
                    param_values,
                    alias=stage_alias,
                    param_refs=param_refs,
                    known_module_attrs=module_attr_map,
                    inline_switch_expr=inline_switch_expr,
                )
                cv_init_lines.append(f"self.{stage_alias} = {stage_name}({', '.join(cv_args)})")
            elif stage_kind == "switch":
                stage_entry = switch_map.get(stage_name)
                if not stage_entry:
                    raise ValueError(f"Unknown switch class in column '{col_alias}': {stage_name}")
                sw_args = _param_expr(
                    stage_entry,
                    stage.get("params", {}),
                    alias=stage_alias,
                    param_refs=stage.get("param_refs", {}),
                    known_module_attrs=module_attr_map,
                )
                cv_init_lines.append(f"self.{stage_alias} = {stage_name}({', '.join(sw_args)})")
            elif stage_kind == "module_ref":
                ref = str(stage.get("ref", "")).strip()
                if not ref:
                    raise ValueError(f"Module-ref stage in column '{col_alias}' needs ref name.")
                module_attr = module_attr_map.get(ref)
                if not module_attr:
                    raise ValueError(f"Unknown module reference '{ref}' in column '{col_alias}'.")
                mod_def = next((m for m in modules if str(m.get("name", "")).strip() == ref), None)
                if not mod_def:
                    raise ValueError(f"Module definition missing for ref '{ref}'.")
                mk = str(mod_def.get("kind", "")).strip()
                mc = str(mod_def.get("class_name", "")).strip()
                if mk == "cv":
                    mentry = cv_map.get(mc)
                else:
                    mentry = switch_map.get(mc)
                if not mentry:
                    raise ValueError(f"Module '{ref}' class not found: {mc}")
                module_forward_args = list(mentry["forward_args"])
            else:
                raise ValueError(f"Unsupported stage kind '{stage_kind}' in column '{col_alias}'.")

            raw_var = f"{stage_alias}_raw"
            if stage_kind == "module_ref":
                fargs = module_forward_args
                if input_mode == "prev":
                    if not prev_value_var:
                        raise ValueError(f"Stage '{stage_alias}' expects previous stage output.")
                    if len(fargs) != 1:
                        raise ValueError(
                            f"Module ref stage '{stage_alias}' in prev mode requires forward(arg1), got {fargs}."
                        )
                    cv_eval_lines.append(f"{raw_var} = self.{module_attr}.forward({prev_value_var})")
                else:
                    if not all(arg in FORWARD_ARG_MAP for arg in fargs):
                        raise ValueError(
                            f"Module ref stage '{stage_alias}' base mode needs mapped args, got {fargs}."
                        )
                    call_args = [FORWARD_ARG_MAP[x] for x in fargs]
                    cv_eval_lines.append(f"{raw_var} = self.{module_attr}.forward({', '.join(call_args)})")
            else:
                fargs = stage_entry["forward_args"]
                if input_mode == "prev":
                    if not prev_value_var:
                        raise ValueError(f"Stage '{stage_alias}' expects previous stage output.")
                    if len(fargs) != 1:
                        raise ValueError(
                            f"Stage '{stage_alias}' in prev mode requires single-arg forward, got {fargs}."
                        )
                    cv_eval_lines.append(f"{raw_var} = self.{stage_alias}.forward({prev_value_var})")
                else:
                    if not all(arg in FORWARD_ARG_MAP for arg in fargs):
                        raise ValueError(
                            f"Stage '{stage_alias}' base mode needs mapped args, got {fargs}."
                        )
                    call_args = [FORWARD_ARG_MAP[x] for x in fargs]
                    cv_eval_lines.append(f"{raw_var} = self.{stage_alias}.forward({', '.join(call_args)})")

            value_var = f"{stage_alias}_value"
            cv_eval_lines.append(f"{value_var} = {_reduce_expr(raw_var, reducer)}")
            prev_value_var = value_var

        if not prev_value_var:
            raise ValueError(f"CV column '{col_alias}' failed to generate output.")
        cv_stack_refs.append(prev_value_var)

    bias_init_lines: list[str] = []
    bias_eval_lines: list[str] = []
    bias_val_refs: list[str] = []
    for i, bias_item in enumerate(biases):
        bname = bias_item.get("name", "")
        if bname not in bias_map:
            raise ValueError(f"Unknown bias class: {bname}")
        bentry = bias_map[bname]
        balias = _safe_ident(bias_item.get("alias") or f"bias{i + 1}", default=f"bias{i + 1}")
        if balias in used_attrs:
            raise ValueError(f"Alias collision: {balias}. Please use unique module/CV/bias names.")
        used_attrs.add(balias)
        barg = _param_expr(
            bentry,
            bias_item.get("params", {}),
            param_refs=bias_item.get("param_refs", {}),
            known_module_attrs=module_attr_map,
        )
        bias_init_lines.append(f"self.{balias} = {bname}({', '.join(barg)})")

        if bentry["forward_args"] == ["cv", "cv_traj"]:
            bias_eval_lines.append(f"{balias}_val = self.{balias}.forward(now_cv, cv_traj)")
        elif bentry["forward_args"] == ["cv", "cv_traj", "bias_traj"]:
            bias_eval_lines.append(
                f"{balias}_val = self.{balias}.forward(now_cv, cv_traj, bias_traj)"
            )
        else:
            raise ValueError(f"Unsupported bias forward args for {bname}: {bentry['forward_args']}")
        bias_val_refs.append(f"{balias}_val")

    neighbor_args = _param_expr(
        neighbor_entry,
        neighbor.get("params", {}),
        param_refs=neighbor.get("param_refs", {}),
        known_module_attrs=module_attr_map,
    )
    neighbor_line = f"self.neighbor = {neighbor_name}({', '.join(neighbor_args)})"

    if procedure == "WTMetaDProcedure":
        cal_sig = "def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):"
    else:
        cal_sig = "def _cal_bias(self, pos, cell, side_array, cv_traj):"

    if neighbor_name == "PCVectorTypesFilter":
        neighbor_eval = "pcvector, filtered_side_array = self.neighbor.forward(pos, cell, side_array)"
    else:
        neighbor_eval = "\n".join(
            [
                "pcvector = self.neighbor.forward(pos, cell, side_array)",
                "filtered_side_array = side_array",
            ]
        )

    cv_eval_block = "\n".join(cv_eval_lines + [f"now_cv = torch.cat([{', '.join(cv_stack_refs)}], dim=0)"])
    bias_eval_block = "\n".join(
        bias_eval_lines
        + [
            f"bias = {' + '.join(bias_val_refs)}",
            "bias = bias + 0 * cell.sum() + 0 * pos.sum()",
        ]
    )

    bias_check_lines: list[str] = []
    for i, bias_item in enumerate(biases):
        balias = _safe_ident(bias_item.get("alias") or f"bias{i + 1}", default=f"bias{i + 1}")
        bias_check_lines.append(f"# validate {balias} sigma/scale dims if present")
        bias_check_lines.append(f"if hasattr(self.{balias}, 'sigma'):")
        bias_check_lines.append(f"    sigma_len = self._tensor_len(self.{balias}.sigma)")
        bias_check_lines.append(
            f"    if sigma_len != self.cv_dim: raise ValueError('Bias {balias} sigma length mismatch: ' + str(sigma_len) + ' != cv_dim ' + str(self.cv_dim))"
        )
        bias_check_lines.append(f"if hasattr(self.{balias}, 'scale'):")
        bias_check_lines.append(f"    scale_len = self._tensor_len(self.{balias}.scale)")
        bias_check_lines.append(
            f"    if scale_len != self.cv_dim: raise ValueError('Bias {balias} scale length mismatch: ' + str(scale_len) + ' != cv_dim ' + str(self.cv_dim))"
        )
    bias_check_block = "\n".join(bias_check_lines)

    repo_root = _resolve_repo_root(str(settings.get("repo_dir", "")).strip() or None)
    work_root = _resolve_work_root(str(settings.get("work_root", "")).strip() or None, repo_root)
    atoms_abs = _safe_abs_or_rel_path(work_root, atoms_path, create_parent=False)
    pt_abs = _safe_abs_or_rel_path(work_root, pt_path)
    script_atoms_path = atoms_path if use_relative_paths else str(atoms_abs)
    script_pt_path = pt_path if use_relative_paths else str(pt_abs)

    if generate_test:
        if procedure == "WTMetaDProcedure":
            test_bias_line = '    "bias_traj": bias_traj[:, 0],'
        else:
            test_bias_line = ""
        test_helper_block = f"""

def _build_ring_side_array(n_atoms: int, device):
    idx_i = torch.arange(n_atoms, device=device, dtype=torch.long)
    idx_j = (idx_i + 1) % n_atoms
    side_array = torch.stack([idx_i, idx_j], dim=1)
    rev_array = torch.stack([idx_j, idx_i], dim=1)
    return torch.cat([side_array, rev_array], dim=0)


def run_generated_example(pt_path: str):
    saved_cv_nums = int({test_saved_cv_nums_expr})
    traj_len = saved_cv_nums + 1
    side_array = _build_ring_side_array(n_atoms, device)
    cv_traj = torch.randn((traj_len, cv_dim), device=device, dtype=dtype)
    bias_traj = torch.randn((traj_len, cv_dim), device=device, dtype=dtype)
    example = {{
        "positions": torch.tensor(atoms.positions, device=device, dtype=dtype),
        "cell": torch.tensor(atoms.cell.array, device=device, dtype=dtype),
        "side_array": side_array,
        "cv_traj": cv_traj,
{test_bias_line}
        "saved_cv_nums": torch.tensor(saved_cv_nums, device=device, dtype=torch.int),
    }}
    loaded = torch.jit.load(pt_path).to(device)
    out = loaded(example)
    print("Example run OK. CV:", out["cv_now"], "Bias:", out["bias"])
"""
        test_main_call = f"    run_generated_example(r\"{script_pt_path}\")"
    else:
        test_helper_block = ""
        test_main_call = ""

    content = f"""import sys
from pathlib import Path
import torch
from ase.io import read

REPO_ROOT = Path(r"{str(repo_root)}")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))
from pydyn.sampling.base import *


atoms = read(r"{script_atoms_path}")
n_atoms = len(atoms)
dtype = {dtype_expr}
device = {device_expr}
cv_internal_dtype = {cv_internal_dtype_expr}
cv_dim = int({cv_dim_expr})
atomic_numbers = {atomic_numbers_expr}


class {class_name}({procedure}):
    @staticmethod
    def _tensor_len(x):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        return int(x.reshape(-1).shape[0])

    def _validate_bias_dims(self):
{_indent(bias_check_block, 2)}

    def __init__(self):
        super().__init__({{"Settings": {{"cv_internal_dtype": cv_internal_dtype}}}})
        self.register_buffer("atomic_numbers", atomic_numbers.to(torch.long))
{_indent(neighbor_line, 2)}
{_indent(chr(10).join(module_init_lines), 2)}
{_indent(chr(10).join(cv_init_lines), 2)}
{_indent(chr(10).join(bias_init_lines), 2)}
        self.cv_dim = int(cv_dim)
        self._validate_bias_dims()

    {cal_sig}
{_indent(neighbor_eval, 2)}
{_indent(cv_eval_block, 2)}
        cv_save = now_cv.detach().clone()
{_indent(bias_eval_block, 2)}
        return bias, cv_save

{_indent(test_helper_block, 0)}

if __name__ == "__main__":
    model = {class_name}()
    model = model.to(device=device, dtype=dtype)
    model.eval()
    scripted_model = torch.jit.script(model)
    scripted_model.save(r"{script_pt_path}")
    print("Saved TorchScript model to: {script_pt_path}")
{test_main_call}
"""
    return content


class GuiHandler(BaseHTTPRequestHandler):
    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, text: str, status: int = 200) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in {"/", "/graph", "/graph.html"}:
            if not GRAPH_UI_PATH.exists():
                self._html("<h1>Missing graph UI file</h1>", status=500)
                return
            self._html(GRAPH_UI_PATH.read_text(encoding="utf-8"))
            return
        if path in {"/builder", "/index.html"}:
            if not UI_PATH.exists():
                self._html("<h1>Missing UI file</h1>", status=500)
                return
            self._html(UI_PATH.read_text(encoding="utf-8"))
            return
        if path == "/api/catalog":
            try:
                qs = parse_qs(parsed.query or "")
                repo_dir = (qs.get("repo_dir", [""])[0] or "").strip()
                work_dir = (qs.get("work_root", [""])[0] or "").strip()
                repo_root = _resolve_repo_root(repo_dir or None)
                work_root = _resolve_work_root(work_dir or None, repo_root)
                workspace_root = _resolve_workspace_root(work_root, None)
                catalog = build_catalog(repo_root)
                self._json(
                    {
                        "catalog": catalog,
                        "repo_dir": str(repo_root),
                        "work_root": str(work_root),
                        "workspace": str(workspace_root),
                        "defaults": {
                            "atoms_path": "uploads/latest.xyz",
                            "py_path": "generated/generated_build_pt.py",
                            "pt_path": "models/generated-model.pt",
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, status=400)
            return
        self._json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        if self.path not in {
            "/api/generate",
            "/api/ingest_xyz",
            "/api/build_pt",
            "/api/open_pt_dir",
            "/api/pick-directory",
            "/api/graph/save",
            "/api/graph/generate",
            "/api/graph/build",
            "/api/graph/validate",
            "/api/graph/load",
        }:
            self._json({"error": "Not found"}, status=404)
            return
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            settings = payload.get("settings", {}) if isinstance(payload, dict) else {}
            if self.path == "/api/pick-directory":
                field = str(payload.get("field", "")).strip()
                initial_dir = str(payload.get("initial_dir", "")).strip()
                title = str(payload.get("title", "")).strip()
                selected = _pick_directory(initial_dir, title)
                if selected is None:
                    self._json({"ok": True, "cancelled": True})
                    return
                resolved = _validate_picked_directory(
                    field,
                    selected,
                    repo_dir=str(payload.get("repo_dir", "")).strip() or None,
                    work_root=str(payload.get("work_root", "")).strip() or None,
                )
                self._json({"ok": True, "path": str(resolved)})
                return
            if self.path == "/api/graph/load":
                if not isinstance(settings, dict):
                    raise ValueError("settings must be an object.")
                repo_root = _resolve_repo_root(str(settings.get("repo_dir", "")).strip() or None)
                work_root = _resolve_work_root(
                    str(settings.get("work_root", "")).strip() or None, repo_root
                )
                workspace_root = _resolve_workspace_root(
                    work_root, str(settings.get("workspace", "")).strip() or None
                )
                path = str(payload.get("path", settings.get("workflow_path", ""))).strip()
                source = _safe_abs_or_rel_path(work_root, path, create_parent=False)
                if not source.exists():
                    raise ValueError(f"Workflow YAML not found: {source}")
                graph = normalized_graph(_load_simple_yaml(source.read_text(encoding="utf-8")))
                graph_settings = graph.setdefault("settings", {})
                # The roots selected in the current editor are authoritative;
                # an imported YAML may carry paths from another machine.
                graph_settings["repo_dir"] = str(repo_root)
                graph_settings["work_root"] = str(work_root)
                graph_settings["workspace"] = str(workspace_root)
                self._json({"ok": True, "graph": graph, "path": _relative_to_work_root(source, work_root)})
                return
            if self.path.startswith("/api/graph/"):
                graph_payload = payload.get("graph", {}) if isinstance(payload, dict) else {}
                if not isinstance(graph_payload, dict):
                    raise ValueError("graph must be an object.")
                graph_settings = graph_payload.get("settings", {})
                if not isinstance(graph_settings, dict):
                    raise ValueError("graph.settings must be an object.")
                repo_root = _resolve_repo_root(str(graph_settings.get("repo_dir", "")).strip() or None)
                work_root = _resolve_work_root(
                    str(graph_settings.get("work_root", "")).strip() or None, repo_root
                )
                workspace_root = _resolve_workspace_root(
                    work_root, str(graph_settings.get("workspace", "")).strip() or None
                )
                graph, plan, artifacts = _graph_bundle(graph_payload, repo_root, work_root, workspace_root)
                if self.path in {"/api/graph/save", "/api/graph/generate"}:
                    self._json(
                        {
                            "ok": True,
                            "mode": plan["mode"],
                            "cv_size": plan["cv_size"],
                            "artifacts": artifacts,
                            "work_root": str(work_root),
                            "workspace": str(workspace_root),
                            "script": (work_root / artifacts["script"]).read_text(encoding="utf-8"),
                        }
                    )
                    return
                script_path = work_root / artifacts["script"]
                pt_path = work_root / artifacts["pt"]
                pt2_path = work_root / artifacts["pt2"]
                deployment_path = (
                    pt2_path if artifacts["deployment_backend"] == "aoti" else pt_path
                )
                if self.path == "/api/graph/build":
                    proc = subprocess.run(
                        [sys.executable, str(script_path)],
                        cwd=str(work_root),
                        capture_output=True,
                        text=True,
                        timeout=1800,
                    )
                    self._json(
                        {
                            "ok": proc.returncode == 0 and deployment_path.exists(),
                            "returncode": proc.returncode,
                            "stdout": proc.stdout[-12000:],
                            "stderr": proc.stderr[-12000:],
                            "pt_exists": pt_path.exists(),
                            "pt2_exists": pt2_path.exists(),
                            "artifacts": artifacts,
                            "work_root": str(work_root),
                            "workspace": str(workspace_root),
                        },
                        status=200 if proc.returncode == 0 and deployment_path.exists() else 400,
                    )
                    return
                if not deployment_path.exists():
                    raise ValueError(
                        f"No {deployment_path.suffix} deployment artifact found. "
                        "Build the workflow before contract validation."
                    )
                validator = repo_root / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "validate_model.py"
                validate_cmd = [
                    sys.executable,
                    str(validator),
                    str(deployment_path),
                    str(
                        _safe_abs_or_rel_path(
                            work_root, str(graph["settings"]["atoms_path"]), create_parent=False
                        )
                    ),
                    "--mode",
                    plan["mode"] if plan["mode"] in {"cvonly", "opes"} else "bias",
                    "--cutoff",
                    str(graph["settings"].get("cutoff", 6.0)),
                    "--cv-size",
                    str(plan["cv_size"]),
                    "--history-size",
                    str(int(graph["settings"].get("history_size", 2))),
                ]
                if plan["mode"] == "opes":
                    validate_cmd.extend(
                        [
                            "--kernel-capacity",
                            str(int(graph["settings"].get("opes_kernel_capacity", 4096))),
                        ]
                    )
                proc = subprocess.run(validate_cmd, cwd=str(work_root), capture_output=True, text=True, timeout=300)
                try:
                    validation = json.loads(proc.stdout) if proc.stdout.strip() else None
                except json.JSONDecodeError:
                    validation = None
                self._json(
                    {
                        "ok": proc.returncode == 0 and bool(validation and validation.get("ok")),
                        "returncode": proc.returncode,
                        "validation": validation,
                        "stdout": proc.stdout[-12000:],
                        "stderr": proc.stderr[-12000:],
                        "artifacts": artifacts,
                        "work_root": str(work_root),
                        "workspace": str(workspace_root),
                    },
                    status=200 if proc.returncode == 0 else 400,
                )
                return
            repo_root = _resolve_repo_root(str(settings.get("repo_dir", "")).strip() or None)
            work_root = _resolve_work_root(
                str(settings.get("work_root", "")).strip() or None, repo_root
            )

            if self.path == "/api/ingest_xyz":
                filename = str(payload.get("filename", "")).strip()
                text = str(payload.get("text", ""))
                if not filename:
                    raise ValueError("filename is required.")
                if not text:
                    raise ValueError("text is required.")
                n_atoms = _parse_xyz_n_atoms(text)
                atom_numbers, bond_pairs = _parse_xyz_atomic_numbers_and_bonds(text)
                rel_path = _save_uploaded_xyz(work_root, filename, text)
                self._json(
                    {
                        "ok": True,
                        "atoms_path": rel_path,
                        "n_atoms": n_atoms,
                        "atomic_numbers": atom_numbers,
                        "bond_pairs": bond_pairs,
                    }
                )
                return

            if self.path == "/api/build_pt":
                settings_payload = payload.get("settings", {}) if isinstance(payload, dict) else {}
                atoms_path_in = str(settings_payload.get("atoms_path", "")).strip() or "uploads/latest.xyz"
                auto_base = _auto_name_from_atoms_path(atoms_path_in)
                py_rel = str(settings_payload.get("py_path", "")).strip() or f"generated/{auto_base}.py"
                pt_rel = str(settings_payload.get("pt_path", "")).strip() or f"models/{auto_base}.pt"

                script_path = _safe_abs_or_rel_path(work_root, py_rel, create_parent=False)
                pt_path = _safe_abs_or_rel_path(work_root, pt_rel)
                if not script_path.exists():
                    raise ValueError(
                        f"Python build script not found: {script_path}. Please click '生成脚本' first."
                    )

                cmd = [sys.executable, str(script_path)]
                proc = subprocess.run(
                    cmd,
                    cwd=str(work_root),
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                self._json(
                    {
                        "ok": proc.returncode == 0,
                        "cmd": cmd,
                        "returncode": proc.returncode,
                        "stdout": proc.stdout[-12000:],
                        "stderr": proc.stderr[-12000:],
                        "pt_exists": pt_path.exists(),
                        "pt_path": str(pt_path.relative_to(work_root))
                        if (work_root == pt_path or work_root in pt_path.parents)
                        else str(pt_path),
                    },
                    status=200 if proc.returncode == 0 else 400,
                )
                return

            if self.path == "/api/open_pt_dir":
                settings_payload = payload.get("settings", {}) if isinstance(payload, dict) else {}
                atoms_path_in = str(settings_payload.get("atoms_path", "")).strip() or "uploads/latest.xyz"
                auto_base = _auto_name_from_atoms_path(atoms_path_in)
                pt_rel = str(settings_payload.get("pt_path", "")).strip() or f"models/{auto_base}.pt"
                pt_path = _safe_abs_or_rel_path(work_root, pt_rel)
                pt_dir = pt_path.parent
                pt_dir.mkdir(parents=True, exist_ok=True)
                _open_folder(pt_dir)
                self._json(
                    {
                        "ok": True,
                        "folder": str(pt_dir.relative_to(work_root))
                        if (work_root == pt_dir or work_root in pt_dir.parents)
                        else str(pt_dir),
                    }
                )
                return

            settings_payload = payload.get("settings", {}) if isinstance(payload, dict) else {}
            atoms_path_in = str(settings_payload.get("atoms_path", "")).strip() or "uploads/latest.xyz"
            auto_base = _auto_name_from_atoms_path(atoms_path_in)
            (work_root / "generated").mkdir(parents=True, exist_ok=True)
            (work_root / "models").mkdir(parents=True, exist_ok=True)
            settings_payload["atoms_path"] = atoms_path_in
            settings_payload["py_path"] = f"generated/{auto_base}.py"
            settings_payload["pt_path"] = f"models/{auto_base}.pt"
            payload["settings"] = settings_payload

            script = generate_script(payload, build_catalog(repo_root), repo_root)
            write_rel = str(settings_payload.get("py_path", "")).strip()
            written_to = ""
            if write_rel:
                target = _safe_abs_or_rel_path(work_root, write_rel)
                target.write_text(script, encoding="utf-8")
                written_to = str(target.relative_to(work_root))
            self._json(
                {
                    "ok": True,
                    "script": script,
                    "written_to": written_to,
                    "auto_py_path": settings_payload.get("py_path", ""),
                    "auto_pt_path": settings_payload.get("pt_path", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "error": str(exc)}, status=400)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), GuiHandler)
    print(f"CV/Bias GUI running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
