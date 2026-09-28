"""Compile a portable pyGAS workflow graph into a dual-artifact build script.

The graph is intentionally a small, explicit language rather than a saved DOM
snapshot.  That makes ``workflow.yaml`` useful to people and to coding agents:
nodes describe the scientific components, edges describe the data/configuration
dependencies, and the compiler is the single source of truth for generated code.
"""

from __future__ import annotations

import ast
import copy
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


RUNTIME_PORTS = {
    "pcvector": "pcvector",
    "side_vector": "pcvector",
    "side_array": "side_array",
    "edge_index": "side_array",
    "pos": "pos",
    "positions": "pos",
    "coords": "pos",
    "cell": "cell",
    "lattice": "cell",
}


def safe_ident(value: str, default: str = "item") -> str:
    result = re.sub(r"[^0-9a-zA-Z_]+", "_", str(value).strip()).strip("_")
    if not result:
        result = default
    return f"m_{result}" if result[0].isdigit() else result


def _catalog_index(catalog: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        kind: {str(item["name"]): item for item in catalog.get(kind, [])}
        for kind in ("neighbor", "cv", "switch", "bias")
    }


def _mode(graph: dict[str, Any]) -> str:
    value = str(graph.get("mode") or graph.get("settings", {}).get("mode") or "metad").lower()
    if value not in {"metad", "cvonly", "opes"}:
        raise ValueError("Workflow mode must be 'metad', 'cvonly', or 'opes'.")
    return value


def _node_ports(node: dict[str, Any], catalog: dict[str, Any], mode: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return input/output port types for a graph node.

    ``switch`` has a configuration output.  It is intentionally distinct from
    runtime tensor ports because a pyGAS switch is usually passed to a CV's
    constructor, not called as a separate value transform in ``_cal_cv``.
    """

    kind = str(node.get("kind", ""))
    name = str(node.get("class_name", ""))
    index = _catalog_index(catalog)
    if kind == "input":
        output = {"pos": "pos", "cell": "cell", "side_array": "side_array"}
        if mode == "metad":
            output.update({"cv_traj": "cv_traj", "bias_traj": "bias_traj"})
        return {}, output
    if kind == "output":
        inputs = {"cv": "cv"}
        if mode == "metad":
            inputs["bias"] = "bias"
        return inputs, {}
    if kind == "neighbor":
        if name not in index["neighbor"]:
            return {}, {}
        return {"pos": "pos", "cell": "cell", "side_array": "side_array"}, {"pcvector": "pcvector", "side_array": "side_array"}
    if kind == "switch":
        if name not in index["switch"]:
            return {}, {}
        return {}, {"switch": "switch"}
    if kind == "cv":
        entry = index["cv"].get(name)
        if not entry:
            return {}, {}
        inputs = {RUNTIME_PORTS[arg]: RUNTIME_PORTS[arg] for arg in entry.get("forward_args", []) if arg in RUNTIME_PORTS}
        if entry.get("requires_switch"):
            inputs["switch_func"] = "switch"
        return inputs, {"value": "value"}
    if kind == "reduce":
        return {"value": "value"}, {"value": "value"}
    if kind == "collect":
        return {"value": "value"}, {"cv": "cv"}
    if kind == "bias":
        entry = index["bias"].get(name)
        if not entry:
            return {}, {}
        inputs = {"cv": "cv", "cv_traj": "cv_traj"}
        if "bias_traj" in entry.get("forward_args", []):
            inputs["bias_traj"] = "bias_traj"
        return inputs, {"bias": "bias"}
    return {}, {}


def _node_index(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = graph.get("nodes", [])
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("The workflow needs nodes.")
    by_id: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("Every node must be an object.")
        node_id = str(node.get("id", "")).strip()
        if not node_id:
            raise ValueError("Every node needs an id.")
        if node_id in by_id:
            raise ValueError(f"Duplicate node id: {node_id}")
        by_id[node_id] = node
    return by_id


def _edge_endpoint(edge: dict[str, Any], side: str) -> tuple[str, str]:
    raw = edge.get(side, {})
    if not isinstance(raw, dict):
        raise ValueError(f"Edge {side} must be an object.")
    node_id = str(raw.get("node", "")).strip()
    port = str(raw.get("port", "")).strip()
    if not node_id or not port:
        raise ValueError(f"Edge {side} needs node and port.")
    return node_id, port


def _is_compatible(source_type: str, target_type: str) -> bool:
    if source_type == target_type:
        return True
    return (source_type, target_type) in {("value", "cv"), ("cv", "value")}


def validate_graph(graph: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    """Validate a graph and return a compilation plan used by the renderer."""

    mode = _mode(graph)
    workflow_version = int(graph.get("version", 1))
    settings = graph.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Workflow settings must be an object.")
    if workflow_version >= 2:
        formats = settings.get("artifact_formats", ["torchscript", "aoti"])
        if isinstance(formats, str):
            formats = [formats]
        formats = [str(item).lower() for item in formats]
        if not formats or set(formats).difference({"torchscript", "aoti"}):
            raise ValueError("artifact_formats may contain only torchscript and aoti.")
        backend = str(settings.get("deployment_backend", "aoti")).lower()
        if backend not in formats:
            raise ValueError("deployment_backend must be one of artifact_formats.")
        if "aoti" in formats and "cuda" not in str(settings.get("device_expr", "")).lower():
            raise ValueError("AOTInductor workflow v2 needs a CUDA device_expr.")
        if int(settings.get("max_neighbors", 512)) <= 0:
            raise ValueError("max_neighbors must be positive.")
        if (
            "aoti" in formats
            and mode in {"metad", "cvonly"}
            and int(settings.get("max_cv_nums", settings.get("history_size", 2))) < 2
        ):
            raise ValueError("AOTInductor history capacity must be at least two.")
        if mode == "opes" and int(settings.get("opes_kernel_capacity", 4096)) <= 0:
            raise ValueError("opes_kernel_capacity must be positive.")
    nodes = _node_index(graph)
    edges = graph.get("edges", [])
    if not isinstance(edges, list):
        raise ValueError("Workflow edges must be a list.")
    index = _catalog_index(catalog)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes.values():
        kind = str(node.get("kind", ""))
        by_kind[kind].append(node)
        if kind in index and str(node.get("class_name", "")) not in index[kind]:
            raise ValueError(f"Unknown {kind} class: {node.get('class_name', '')}")
        if kind not in {"input", "output", "neighbor", "switch", "cv", "reduce", "collect", "bias"}:
            raise ValueError(f"Unsupported graph node kind: {kind}")
    if len(by_kind["input"]) != 1 or len(by_kind["output"]) != 1:
        raise ValueError("A workflow must have exactly one Inputs node and one Outputs node.")
    if len(by_kind["neighbor"]) != 1:
        raise ValueError("A workflow must have exactly one Neighbor node.")
    if not by_kind["cv"] or len(by_kind["collect"]) != 1:
        raise ValueError("Add at least one CV node and exactly one Collect CV node.")
    if mode == "metad" and not by_kind["bias"]:
        raise ValueError("MetaD workflows need at least one Bias node.")
    if mode in {"cvonly", "opes"} and by_kind["bias"]:
        raise ValueError(f"{mode.upper()} workflows cannot contain legacy Bias nodes.")

    incoming: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    outgoing: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for number, edge in enumerate(edges, start=1):
        if not isinstance(edge, dict):
            raise ValueError(f"Edge #{number} must be an object.")
        source_id, source_port = _edge_endpoint(edge, "source")
        target_id, target_port = _edge_endpoint(edge, "target")
        if source_id not in nodes or target_id not in nodes:
            raise ValueError(f"Edge #{number} references a missing node.")
        _, source_ports = _node_ports(nodes[source_id], catalog, mode)
        target_ports, _ = _node_ports(nodes[target_id], catalog, mode)
        if source_port not in source_ports:
            raise ValueError(f"Edge #{number}: {source_id}.{source_port} is not an output port.")
        if target_port not in target_ports:
            raise ValueError(f"Edge #{number}: {target_id}.{target_port} is not an input port.")
        if not _is_compatible(source_ports[source_port], target_ports[target_port]):
            raise ValueError(
                f"Edge #{number}: cannot connect {source_ports[source_port]} to {target_ports[target_port]}."
            )
        incoming[(target_id, target_port)].append(edge)
        outgoing[(source_id, source_port)].append(edge)

    multi_inputs = {("collect", "value"), ("output", "cv"), ("output", "bias")}
    for node in nodes.values():
        node_id = str(node["id"])
        input_ports, _ = _node_ports(node, catalog, mode)
        for port in input_ports:
            found = incoming[(node_id, port)]
            if not found:
                raise ValueError(f"{node.get('title') or node_id} is missing input '{port}'.")
            if (str(node.get("kind")), port) not in multi_inputs and len(found) > 1:
                raise ValueError(f"{node.get('title') or node_id}.{port} can have only one source.")

    # Only paths feeding the collective CV output are meaningful; catching this
    # here prevents a visually connected but semantically inert graph.
    output_node = by_kind["output"][0]
    cv_sources = incoming[(str(output_node["id"]), "cv")]
    if len(cv_sources) != 1 or _edge_endpoint(cv_sources[0], "source")[0] not in {str(x["id"]) for x in by_kind["collect"]}:
        raise ValueError("Outputs.cv must be connected from exactly one Collect CV node.")
    collector = nodes[_edge_endpoint(cv_sources[0], "source")[0]]
    collected = incoming[(str(collector["id"]), "value")]
    if not collected:
        raise ValueError("Collect CV needs at least one incoming value.")
    cv_size = 0
    for edge in collected:
        source_id, _ = _edge_endpoint(edge, "source")
        source = nodes[source_id]
        if str(source.get("kind")) == "reduce":
            output_size = 1
        else:
            explicit_size = source.get("output_size")
            if explicit_size is not None:
                try:
                    output_size = int(explicit_size)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{source.get('title') or source_id}.output_size must be a positive integer.") from exc
            else:
                class_name = str(source.get("class_name", ""))
                output_size = index.get("cv", {}).get(class_name, {}).get("output_size")
            if output_size is None:
                raise ValueError(
                    f"{source.get('title') or source_id} has a dynamic output size; "
                    "connect it through a Reduce node or record an explicit positive output_size."
                )
        if output_size < 1:
            raise ValueError(f"{source.get('title') or source_id}.output_size must be a positive integer.")
        cv_size += output_size
    if mode == "opes":
        opes = graph.get("settings", {}).get("opes", {})
        if not isinstance(opes, dict):
            raise ValueError("settings.opes must be a mapping.")
        opes_mode = str(opes.get("mode", "")).upper()
        if opes_mode not in {"METAD", "EXPLORE"}:
            raise ValueError("OPES graph setting 'mode' must be METAD or EXPLORE.")
        for name in ("temperature", "barrier", "pace"):
            if name not in opes or float(opes[name]) <= 0:
                raise ValueError(f"OPES graph setting {name!r} must be explicit and positive.")
        if "bias_factor" not in opes:
            raise ValueError("OPES graph setting 'bias_factor' must be explicit.")
        bias_factor = opes["bias_factor"]
        if isinstance(bias_factor, str):
            if bias_factor.strip().lower() not in {"inf", "infinity"}:
                raise ValueError("OPES bias_factor must be > 1 or 'inf'.")
            if opes_mode == "EXPLORE":
                raise ValueError("OPES EXPLORE cannot use an infinite bias_factor.")
        elif float(bias_factor) <= 1.0:
            raise ValueError("OPES bias_factor must be greater than one.")
        if "sigma" not in opes:
            raise ValueError("OPES graph setting 'sigma' must be explicit (values or ADAPTIVE).")
        sigma = opes["sigma"]
        if isinstance(sigma, list) and len(sigma) != cv_size:
            raise ValueError("OPES sigma list must match the ordered CV dimension.")
        if not isinstance(sigma, list) and str(sigma).upper() != "ADAPTIVE":
            raise ValueError("OPES sigma must be a dimension-matched list or ADAPTIVE.")
        for name in ("periodic_min", "periodic_max"):
            if name not in opes:
                raise ValueError(f"OPES graph setting {name!r} must be explicit.")
        for name in ("periodic_min", "periodic_max", "sigma_min"):
            value = opes.get(name, None)
            if isinstance(value, list) and len(value) != cv_size:
                raise ValueError(f"OPES {name} list must match the ordered CV dimension.")
    if mode == "metad":
        if not incoming[(str(output_node["id"]), "bias")]:
            raise ValueError("MetaD Outputs.bias needs a Bias connection.")
        output_bias_nodes = {
            _edge_endpoint(edge, "source")[0]
            for edge in incoming[(str(output_node["id"]), "bias")]
        }
        bias_nodes = {str(bias["id"]) for bias in by_kind["bias"]}
        if output_bias_nodes != bias_nodes:
            raise ValueError("Every Bias node must connect directly to Outputs.bias.")
        for bias in by_kind["bias"]:
            cv_edges = incoming[(str(bias["id"]), "cv")]
            if len(cv_edges) != 1 or _edge_endpoint(cv_edges[0], "source")[0] != str(collector["id"]):
                raise ValueError("Each Bias.cv input must come from the Collect CV node.")

    for node in by_kind["cv"] + by_kind["reduce"] + by_kind["switch"]:
        node_id = str(node["id"])
        has_output = any(outgoing[(node_id, port)] for port in _node_ports(node, catalog, mode)[1])
        if not has_output:
            raise ValueError(f"{node.get('title') or node_id} has no consumer; remove it or connect its output.")

    # Config edges are construction dependencies, not runtime steps.  The rest
    # must be acyclic so an agent can reason about evaluation order.
    runtime_nodes = [node_id for node_id, node in nodes.items() if node.get("kind") not in {"input", "output", "switch"}]
    indegree = {node_id: 0 for node_id in runtime_nodes}
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        source_id, _ = _edge_endpoint(edge, "source")
        target_id, target_port = _edge_endpoint(edge, "target")
        if target_port == "switch_func" or source_id not in indegree or target_id not in indegree:
            continue
        adjacency[source_id].append(target_id)
        indegree[target_id] += 1
    queue = deque(node_id for node_id in runtime_nodes if indegree[node_id] == 0)
    order: list[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        for next_id in adjacency[current]:
            indegree[next_id] -= 1
            if indegree[next_id] == 0:
                queue.append(next_id)
    if len(order) != len(runtime_nodes):
        raise ValueError("Runtime graph contains a cycle.")

    return {
        "mode": mode,
        "nodes": nodes,
        "edges": edges,
        "incoming": incoming,
        "outgoing": outgoing,
        "order": order,
        "collector_id": str(collector["id"]),
        "cv_size": cv_size,
    }


def _param_expression(
    entry: dict[str, Any],
    values: dict[str, Any],
    refs: dict[str, str],
    attr_by_id: dict[str, str],
) -> list[str]:
    result: list[str] = []
    for param in entry.get("params", []):
        name = str(param["name"])
        reference = str(refs.get(name, "")).strip()
        if reference:
            if reference not in attr_by_id:
                raise ValueError(f"Parameter '{name}' references unknown node '{reference}'.")
            value = f"self.{attr_by_id[reference]}"
        elif name == "n_atoms":
            value = "n_atoms"
        elif name in {"numbers", "atomic_types"}:
            value = "self.atomic_numbers"
        elif name == "bonds":
            raw = str(values.get(name, "")).strip()
            value = raw or "torch.tensor([[1, 1]], dtype=torch.long)"
        elif name == "internal_dtype":
            raw = str(values.get(name, "")).strip()
            value = raw or "cv_internal_dtype"
        else:
            raw = str(values.get(name, "")).strip()
            if raw:
                value = raw
                if param.get("type_hint") == "tensor" and raw.startswith("["):
                    value = f"torch.tensor({raw})"
                elif param.get("type_hint") == "tensor" and re.fullmatch(r"[-+0-9.eE, ]+", raw) and "," in raw:
                    value = f"torch.tensor([{raw}])"
            else:
                value = str(param.get("default", "")).strip() or "None"
        result.append(f"{name}={value}")
    return result


def _indent(block: str, level: int = 1) -> str:
    prefix = "    " * level
    return "\n".join(prefix + line if line else "" for line in block.splitlines())


def _reduce_expression(source: str, operation: str) -> str:
    operation = operation.lower().strip()
    if operation == "mean":
        return f"{source}.reshape(-1).mean().unsqueeze(0)"
    if operation == "sum":
        return f"{source}.reshape(-1).sum().unsqueeze(0)"
    if operation == "first":
        return f"{source}.reshape(-1)[:1]"
    return f"{source}.reshape(-1)"


def _source_var(
    plan: dict[str, Any],
    target_id: str,
    target_port: str,
    values: dict[str, str],
) -> str:
    edges = plan["incoming"][(target_id, target_port)]
    if len(edges) != 1:
        raise ValueError(f"{target_id}.{target_port} needs one source.")
    source_id, source_port = _edge_endpoint(edges[0], "source")
    key = f"{source_id}.{source_port}"
    if key not in values:
        raise ValueError(f"No generated value for {key}; check graph ordering.")
    return values[key]


def render_workflow_script(graph: dict[str, Any], catalog: dict[str, Any], repo_root: Path) -> str:
    """Render a standalone build script after validating the saved graph."""

    plan = validate_graph(graph, catalog)
    mode = plan["mode"]
    nodes: dict[str, dict[str, Any]] = plan["nodes"]
    index = _catalog_index(catalog)
    settings = graph.get("settings", {})
    class_name = safe_ident(str(settings.get("class_name", "GraphWorkflow")), "GraphWorkflow")
    atoms_path = str(settings.get("atoms_path", "")).strip()
    pt_path = str(settings.get("pt_path", "")).strip()
    if not atoms_path or not pt_path:
        raise ValueError("Workflow settings need atoms_path and pt_path.")
    dtype = str(settings.get("dtype_expr", "torch.double")).strip() or "torch.double"
    device = str(settings.get("device_expr", "torch.device('cpu')")).strip() or "torch.device('cpu')"
    cv_internal_dtype = str(settings.get("cv_internal_dtype_expr", "None")).strip() or "None"
    workflow_version = int(graph.get("version", 1))
    artifact_formats = settings.get("artifact_formats", ["torchscript", "aoti"])
    if isinstance(artifact_formats, str):
        artifact_formats = [artifact_formats]
    deployment_backend = str(settings.get("deployment_backend", "aoti"))
    cutoff = float(settings.get("cutoff", 6.0))
    max_neighbors = int(settings.get("max_neighbors", 512))
    max_cv_nums = max(2, int(settings.get("max_cv_nums", settings.get("history_size", 2))))
    opes_capacity = int(settings.get("opes_kernel_capacity", 4096))

    attr_by_id: dict[str, str] = {}
    used_attrs: set[str] = {"neighbor"}
    for node_id, node in nodes.items():
        if node.get("kind") in {"input", "output", "neighbor", "reduce", "collect"}:
            continue
        attr = safe_ident(str(node.get("alias") or node.get("title") or node_id), "node")
        if attr in used_attrs:
            raise ValueError(f"Node aliases collide: {attr}")
        used_attrs.add(attr)
        attr_by_id[node_id] = attr

    init_lines: list[str] = []
    neighbor = next(node for node in nodes.values() if node.get("kind") == "neighbor")
    neighbor_entry = index["neighbor"][str(neighbor["class_name"])]
    init_lines.append(
        f"self.neighbor = {neighbor['class_name']}({', '.join(_param_expression(neighbor_entry, neighbor.get('params', {}), {}, attr_by_id))})"
    )
    for node in nodes.values():
        if node.get("kind") != "switch":
            continue
        entry = index["switch"][str(node["class_name"])]
        attr = attr_by_id[str(node["id"])]
        init_lines.append(f"self.{attr} = {node['class_name']}({', '.join(_param_expression(entry, node.get('params', {}), {}, attr_by_id))})")
    for node in nodes.values():
        if node.get("kind") != "cv":
            continue
        entry = index["cv"][str(node["class_name"])]
        refs: dict[str, str] = {}
        config = plan["incoming"][(str(node["id"]), "switch_func")]
        if config:
            refs["switch_func"] = _edge_endpoint(config[0], "source")[0]
        attr = attr_by_id[str(node["id"])]
        init_lines.append(f"self.{attr} = {node['class_name']}({', '.join(_param_expression(entry, node.get('params', {}), refs, attr_by_id))})")
    for node in nodes.values():
        if node.get("kind") != "bias":
            continue
        entry = index["bias"][str(node["class_name"])]
        attr = attr_by_id[str(node["id"])]
        init_lines.append(f"self.{attr} = {node['class_name']}({', '.join(_param_expression(entry, node.get('params', {}), {}, attr_by_id))})")

    values: dict[str, str] = {
        "input.pos": "pos",
        "input.cell": "cell",
        "input.side_array": "side_array",
        "input.cv_traj": "cv_traj",
        "input.bias_traj": "bias_traj",
    }
    input_node = next(node for node in nodes.values() if node.get("kind") == "input")
    input_id = str(input_node["id"])
    values = {key.replace("input.", f"{input_id}."): value for key, value in values.items()}
    neighbor_id = str(neighbor["id"])
    neighbor_name = str(neighbor["class_name"])
    if neighbor_name == "PCVectorTypesFilter":
        neighbor_eval = "pcvector, filtered_side_array = self.neighbor.forward(pos, cell, side_array)"
    else:
        neighbor_eval = "pcvector = self.neighbor.forward(pos, cell, side_array)\nfiltered_side_array = side_array"
    values[f"{neighbor_id}.pcvector"] = "pcvector"
    values[f"{neighbor_id}.side_array"] = "filtered_side_array"

    eval_lines: list[str] = [neighbor_eval]
    collector_values: list[str] = []
    for node_id in plan["order"]:
        node = nodes[node_id]
        kind = str(node.get("kind"))
        if kind in {"neighbor", "bias"}:
            continue
        if kind == "cv":
            entry = index["cv"][str(node["class_name"])]
            args: list[str] = []
            for arg in entry.get("forward_args", []):
                port = RUNTIME_PORTS.get(arg)
                if not port:
                    raise ValueError(f"Unsupported CV forward argument: {arg}")
                args.append(_source_var(plan, node_id, port, values))
            raw = f"{attr_by_id[node_id]}_raw"
            eval_lines.append(f"{raw} = self.{attr_by_id[node_id]}.forward({', '.join(args)})")
            values[f"{node_id}.value"] = raw
        elif kind == "reduce":
            source = _source_var(plan, node_id, "value", values)
            raw = f"{safe_ident(str(node.get('alias') or node_id), 'reduce')}_value"
            eval_lines.append(f"{raw} = {_reduce_expression(source, str(node.get('params', {}).get('operation', 'mean')))}")
            values[f"{node_id}.value"] = raw
        elif kind == "collect":
            sources = [_edge_endpoint(edge, "source") for edge in plan["incoming"][(node_id, "value")]]
            collector_values = [values[f"{source_id}.{source_port}"] for source_id, source_port in sources]
            eval_lines.append(f"now_cv = torch.cat([{', '.join(collector_values)}], dim=0)")
            values[f"{node_id}.cv"] = "now_cv"

    if not collector_values:
        raise ValueError("Collect CV did not produce a CV vector.")
    bias_lines: list[str] = []
    bias_values: list[str] = []
    procedure = "MetaDProcedure"
    if mode == "metad":
        for node in nodes.values():
            if node.get("kind") != "bias":
                continue
            entry = index["bias"][str(node["class_name"])]
            attr = attr_by_id[str(node["id"])]
            variable = f"{attr}_value"
            if "bias_traj" in entry.get("forward_args", []):
                procedure = "WTMetaDProcedure"
                bias_lines.append(f"{variable} = self.{attr}.forward(now_cv, cv_traj, bias_traj)")
            else:
                bias_lines.append(f"{variable} = self.{attr}.forward(now_cv, cv_traj)")
            bias_values.append(variable)

    if mode in {"cvonly", "opes"}:
        cal_signature = "def _cal_cv(self, pos, cell, side_array):"
        cal_body = "\n".join(eval_lines + ["return now_cv"])
        procedure = "CVOnlyProcedure" if mode == "cvonly" else "OPESProcedure"
    else:
        cal_signature = (
            "def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):"
            if procedure == "WTMetaDProcedure"
            else "def _cal_bias(self, pos, cell, side_array, cv_traj):"
        )
        cal_body = "\n".join(
            eval_lines
            + ["cv_save = now_cv.detach().clone()"]
            + bias_lines
            + [f"bias = {' + '.join(bias_values)}", "bias = bias + 0 * pos.sum() + 0 * cell.sum()", "return bias, cv_save"]
        )

    if mode == "opes":
        opes_config = copy.deepcopy(settings.get("opes", {}))
        super_config = repr({"Settings": {"cv_size": plan["cv_size"]}, "OPES": opes_config})
    else:
        super_config = '{"Settings": {"cv_internal_dtype": cv_internal_dtype}}'

    if workflow_version <= 1:
        build_body = f'''torch.jit.script(model).save(r"{pt_path}")
    print("Saved TorchScript model to:", r"{pt_path}")'''
    else:
        route = "bias" if mode == "metad" else mode
        build_body = f'''i, j = neighbor_list("ij", atoms, {cutoff}, self_interaction=False)
    side_array = torch.as_tensor(
        np.column_stack((i, j)), device=device, dtype=torch.int64
    ).reshape(-1, 2)
    example_inputs = {{
        "positions": torch.as_tensor(atoms.positions, device=device, dtype=dtype),
        "cell": torch.as_tensor(atoms.cell.array, device=device, dtype=dtype),
        "side_array": side_array,
    }}
    if "{route}" in ("bias", "cvonly"):
        example_inputs.update({{
            "cv_traj": torch.zeros(({max_cv_nums}, {plan['cv_size']}), device=device, dtype=dtype),
            "bias_traj": torch.zeros(({max_cv_nums},), device=device, dtype=dtype),
            "saved_cv_nums": torch.tensor(2, device=device, dtype=torch.int32),
        }})
    elif "{route}" == "opes":
        example_inputs.update(model.initialize_state({opes_capacity}))
        example_inputs["opes_step"] = torch.tensor(0, device=device, dtype=torch.int64)
    bundle = export_model_bundle(
        model,
        example_inputs,
        str(Path(r"{pt_path}").with_suffix("")),
        route="{route}",
        formats={tuple(str(item) for item in artifact_formats)!r},
        deployment_backend={deployment_backend!r},
        neighbor_rc={cutoff},
        max_neighbors={max_neighbors},
        scientific_metadata={repr(settings.get('scientific_metadata', {}))},
        build_source=__file__,
        workflow={str(settings.get('workflow_path', 'workflow.yaml'))!r},
        structure=r"{atoms_path}",
        overwrite=True,
    )
    print("Saved artifact manifest to:", bundle.manifest)'''

    return f'''import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list

REPO_ROOT = Path(r"{repo_root}")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))
from pydyn.sampling.base import *


atoms = read(r"{atoms_path}")
n_atoms = len(atoms)
dtype = {dtype}
device = {device}
cv_internal_dtype = {cv_internal_dtype}


class {class_name}({procedure}):
    def __init__(self):
        super().__init__({super_config})
        self.register_buffer("atomic_numbers", torch.from_numpy(atoms.get_atomic_numbers()).to(torch.long))
{_indent(chr(10).join(init_lines), 2)}
        self.cv_dim = {plan['cv_size']}

    {cal_signature}
{_indent(cal_body, 2)}


if __name__ == "__main__":
    model = {class_name}().to(device=device, dtype=dtype).eval()
    {build_body}
'''


def workflow_markdown(graph: dict[str, Any], catalog: dict[str, Any]) -> str:
    """Create a compact agent-readable report from the canonical graph."""

    plan = validate_graph(graph, catalog)
    settings = graph.get("settings", {})
    lines = [
        "# pyGAS workflow",
        "",
        f"- Mode: `{plan['mode']}`",
        f"- CV dimension: `{plan['cv_size']}`",
        f"- Structure: `{settings.get('atoms_path', '')}`",
        f"- Model target: `{settings.get('pt_path', '')}`",
        f"- Neighbour cutoff: `{settings.get('cutoff', '')}`",
        "",
        "## Nodes",
        "",
        "| ID | Role | Implementation | Parameters |",
        "| --- | --- | --- | --- |",
    ]
    for node in graph.get("nodes", []):
        params = node.get("params", {})
        compact_params = ", ".join(f"{key}={value}" for key, value in params.items()) or "—"
        lines.append(
            f"| `{node.get('id', '')}` | {node.get('kind', '')} | `{node.get('class_name', '') or node.get('title', '')}` | {compact_params} |"
        )
    lines.extend(["", "## Connections", ""])
    for edge in graph.get("edges", []):
        source_id, source_port = _edge_endpoint(edge, "source")
        target_id, target_port = _edge_endpoint(edge, "target")
        mark = "configuration" if target_port == "switch_func" else "runtime"
        lines.append(f"- `{source_id}.{source_port}` → `{target_id}.{target_port}` ({mark})")
    lines.extend(
        [
            "",
            "## Handoff",
            "",
            "The generated build script is a direct rendering of this graph. Workflow v2 builds the requested `.pt`/`.pt2` bundle and manifest; workflow v1 retains TorchScript-only behavior. Run contract validation before handing either backend to GPUMD.",
            "",
        ]
    )
    return "\n".join(lines)


def normalized_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Return a plain-data copy suitable for YAML/JSON persistence."""

    result = copy.deepcopy(graph)
    result["version"] = int(result.get("version", 1))
    settings = result.setdefault("settings", {})
    if result["version"] >= 2:
        formats = settings.setdefault("artifact_formats", ["torchscript", "aoti"])
        if isinstance(formats, str):
            settings["artifact_formats"] = [formats]
        settings.setdefault("deployment_backend", "aoti")
    result["mode"] = _mode(result)
    return result
