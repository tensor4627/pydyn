"""Portable configuration identities for complete force-evaluator restart."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import sys

import numpy as np

from .evaluator import ForceEvaluator, ForceRegistry


# Nested composite/legacy/bead adapters call model_identity through their
# ordinary checkpoint_identity protocol. Share slot numbers for this traversal.
_model_slots = ContextVar("checkpoint_model_slots", default=None)
_visited_models = ContextVar("checkpoint_visited_models", default=None)


@contextmanager
def capture_models():
    """Keep the actual providers visited while fingerprinting this configuration."""
    models = []
    token = _visited_models.set(models)
    try:
        yield models
    finally:
        _visited_models.reset(token)


def _stateful_models(models, owned):
    """Group each stateful provider's occurrences in force-route order."""
    existing = {id(component) for component in owned}
    groups = {}
    for slot, model in enumerate(models):
        if id(model) in existing:
            continue
        save = getattr(model, "state_dict", None)
        load = getattr(model, "load_state_dict", None)
        if save is None and load is None:
            continue
        if not (callable(save) and callable(load)):
            raise TypeError(f"Force provider {_class_name(model)} needs paired checkpoint state methods")
        if id(model) not in groups:
            groups[id(model)] = (model, [])
        groups[id(model)][1].append(slot)
    return list(groups.values())


def collect_model_state(models, owned, state, conditions):
    from ..checkpoint import copy_payload

    records = []
    for model, slots in _stateful_models(models, owned):
        payload = model.state_dict(state, conditions)
        if not isinstance(payload, dict):
            raise TypeError(f"Force provider {_class_name(model)} state_dict must return a dictionary")
        records.append({"slots": slots, "state": copy_payload(payload)})
    return records


def stage_model_state(models, owned, records):
    """Reject missing state or a different sharing pattern before loading the driver."""
    groups = _stateful_models(models, owned)
    if not isinstance(records, list) or len(records) != len(groups):
        raise ValueError("Checkpoint lacks matching state for the configured force providers")
    loads = []
    for (model, slots), record in zip(groups, records):
        if (not isinstance(record, dict) or record.get("slots") != slots
                or not isinstance(record.get("state"), dict)):
            raise ValueError(f"Checkpoint force provider slots or state differ for {_class_name(model)}")
        loads.append((model, record["state"]))
    return loads


def evaluator_graph(evaluators, hooks):
    """Link every physical provider occurrence to a trajectory-local slot."""
    slots = {}
    token = _model_slots.set(slots)
    try:
        return {"evaluators": [evaluator_identity(item) for item in evaluators],
                "hook_models": [slots.get(id(hook)) for hook in hooks]}
    finally:
        _model_slots.reset(token)


def _class_name(value):
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _portable(value):
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError("configuration mappings require string keys")
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError("configuration arrays require a real numeric or Boolean dtype")
        return np.array(value, copy=True)
    if isinstance(value, np.generic):
        if value.dtype.kind in "biuf":
            return {"b": bool, "i": int, "u": int, "f": float}[value.dtype.kind](value)
        raise TypeError(f"unsupported configuration scalar {value.dtype}")
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError(f"unsupported configuration value {_class_name(value)}")


def model_identity(model):
    """Describe a provider's current physical configuration and capabilities.

    A custom provider declares a portable configuration with
    `checkpoint_identity()`. Include every parameter that changes the
    results, plus the content fingerprint of any external potential.
    """
    # Subclasses can change results and must declare their own configuration.
    describe = (getattr(model, "checkpoint_identity", None)
                if "checkpoint_identity" in vars(type(model)) else None)
    if not callable(describe):
        raise TypeError(f"Force provider {_class_name(model)} requires checkpoint_identity()")
    visited = _visited_models.get()
    if visited is not None:
        visited.append(model)
    slots = _model_slots.get()
    slot = {} if slots is None else {"slot": slots.setdefault(id(model), len(slots))}
    try:
        configuration = _portable(describe())
    except TypeError as exc:
        raise TypeError(f"Force provider {_class_name(model)}: {exc}") from exc
    properties = ForceRegistry._declared_properties(model)
    return {**slot, "type": _class_name(model), "configuration": configuration,
            "properties": None if properties is None else sorted(properties)}


def evaluator_identity(evaluator):
    """Describe the default provider and explicit property routes.

    Reference numbers are assigned by traversal so aliases are preserved
    across independently constructed evaluators.
    """
    if type(evaluator) is not ForceEvaluator:
        describe = (getattr(evaluator, "checkpoint_identity", None)
                    if "checkpoint_identity" in vars(type(evaluator)) else None)
        if callable(describe):
            return {"type": _class_name(evaluator), "configuration": _portable(describe())}
        raise TypeError(f"Force evaluator {_class_name(evaluator)} requires checkpoint_identity()")
    registry = evaluator.registry
    if type(registry) is not ForceRegistry:
        describe = getattr(registry, "checkpoint_identity", None)
        if callable(describe):
            return {"registry_type": _class_name(registry), "configuration": _portable(describe())}
        raise TypeError(f"Force registry {_class_name(registry)} requires checkpoint_identity()")
    providers = []
    indices = {}

    def register(model):
        key = id(model)
        if key not in indices:
            indices[key] = len(providers)
            providers.append(model_identity(model))
        return indices[key]

    default = None if registry.default_model is None else register(registry.default_model)
    routes = {prop: register(model) for prop, model in sorted(registry._providers.items())}
    return {"default": default, "routes": routes, "providers": providers}


def neighbor_identity(neighbors):
    """Describe search configuration without runtime caches or capacities."""
    if neighbors is None:
        return None
    cls = type(neighbors)
    module = sys.modules.get(cls.__module__)
    name = _class_name(neighbors)
    if name == "pydyn.neighbors.cuda_neighbor.CudaNeighborList" and cls is module.CudaNeighborList:
        configuration = {"cutoff": neighbors.rc, "atoms": neighbors.N}
    elif name == "pydyn.neighbors.small_cell_neighbor.SmallCellNeighborList" and cls is module.SmallCellNeighborList:
        configuration = {"cutoff": neighbors.cutoff}
    elif name == "pydyn.neighbors.verlet_cuda_neighbor.VerletCudaNeighborList" and cls is module.VerletCudaNeighborList:
        configuration = {key: getattr(neighbors, key) for key in (
            "N", "cutoff", "skin", "list_type", "every", "delay",
            "check", "safety_check", "cell_policy",
        )}
    elif name == "pydyn.neighbors.shared.NeighborView" and cls is module.NeighborView:
        service = neighbors.service
        configuration = {"cutoff": neighbors.cutoff, "list_type": neighbors.list_type,
                         "master_cutoff": service.cutoff, "skin": service.skin,
                         "cell_policy": service.cell_policy}
    else:
        describe = getattr(neighbors, "checkpoint_identity", None)
        if not callable(describe):
            raise TypeError(f"neighbor provider {_class_name(neighbors)} requires checkpoint_identity()")
        configuration = describe()
    return {"type": _class_name(neighbors), "configuration": configuration}


def eager_model_fingerprint(model):
    """Identify an in-memory eager module with an explicit forward configuration."""
    import torch

    describe = getattr(model, "checkpoint_identity", None)
    if not callable(describe):
        raise TypeError(f"eager module {_class_name(model)} requires checkpoint_identity() "
                        "to identify its forward configuration")
    tensors = []
    for kind, sequence in (("parameter", model.named_parameters(remove_duplicate=False)),
                           ("buffer", model.named_buffers(remove_duplicate=False))):
        for name, tensor in sequence:
            if tensor.layout != torch.strided or tensor.is_quantized:
                raise TypeError(f"unsupported eager {kind} storage for {name}")
            data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            tensors.append({"kind": kind, "name": name, "dtype": str(tensor.dtype),
                            "shape": list(tensor.shape), "sha256": hashlib.sha256(data).hexdigest()})
    return {"configuration": _portable(describe()), "tensors": tensors,
            "modules": [[name, _class_name(module)]
                        for name, module in model.named_modules(remove_duplicate=False)]}
