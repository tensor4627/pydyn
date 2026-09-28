"""Paired full-step restart for the supported PyDyn ensembles, outside its core.

Never loads arbitrary Python objects. A generation is visible only after its
checksum manifest is published. Old generations are intentionally retained.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid
from collections.abc import Mapping

import cupy as cp
import numpy as np
import torch

from pydyn.state import State, NHThermostatExtension, MTTKBarostatExtension


_EXTENSIONS = {"nh_thermostat": NHThermostatExtension, "mttk_barostat": MTTKBarostatExtension}
_STATE_FIELDS = ("r", "p", "m", "box", "atomic_number", "pbc")


def _cpu(value):
    if isinstance(value, cp.ndarray):
        return torch.from_numpy(cp.asnumpy(value).copy())
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def _gpu(value):
    if isinstance(value, torch.Tensor):
        return cp.asarray(value.numpy())
    if isinstance(value, dict):
        return {key: _gpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_gpu(item) for item in value)
    return value


def _describe(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (cp.ndarray, np.ndarray)):
        return _cpu(value).tolist()
    if isinstance(value, Mapping):
        return {str(key): _describe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_describe(item) for item in value]
    module = type(value).__module__
    if not module.startswith("pydyn.") or not hasattr(value, "__dict__"):
        raise TypeError(f"Unsupported restart configuration: {type(value).__name__}")
    return {"type": module + "." + type(value).__qualname__,
            "parameters": {key: _describe(item) for key, item in vars(value).items()
                           if key not in ("force_evaluator", "op_list", "_force_plan", "_force_plan_signature")}}


def _signature(sim, physical_id):
    if not isinstance(physical_id, str) or not physical_id:
        raise ValueError("physical_id must identify the physical potential and its parameters/hash")
    return {"physical_id": physical_id, "dt": sim.dt,
            "ensemble": _describe(sim.ensemble), "context": _describe(sim.context),
            "operators": [[_describe(op), fraction] for op, fraction in sim.ensemble.op_list]}


def _digest(path):
    with path.open("rb") as handle:
        result = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save_checkpoint(sim, bias, path, *, physical_id):
    """Save a pair at a complete step; path names the published JSON manifest."""
    if bias._sim is not sim or not sim._initialized or sim._failed or bias._failed or bias._active or bias._pending is not None:
        raise RuntimeError("Checkpoint requires an initialized, successful complete MD step")
    if sim.step_count != bias.runtime.last_step:
        raise ValueError("Cannot checkpoint mismatched MD/sampling clocks")
    bias._assert_geometry(sim.state)
    signature = _signature(sim, physical_id)
    extensions = {}
    for name, extension in sim.state.iter_extensions():
        if name not in _EXTENSIONS or type(extension) is not _EXTENSIONS[name]:
            raise TypeError(f"Exact restart does not support extension {name}")
        extensions[name] = _cpu(vars(extension))
    md = {"schema": "pydyn-pygas-md-v1", "signature": signature,
          "step": sim.step_count, "time": sim.time,
          "state": {key: _cpu(getattr(sim.state, key)) for key in _STATE_FIELDS},
          "extensions": extensions}
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    generation = target.parent / (target.stem + "." + uuid.uuid4().hex)
    generation.mkdir()
    md_path, bias_path = generation / "md.pt", generation / "sampling.pt"
    torch.save(md, md_path)
    torch.save(bias.runtime.state_dict(), bias_path)
    manifest = {"schema": "pydyn-pygas-pair-v1", "step": sim.step_count,
                "files": {name: {"path": str(file.relative_to(target.parent)), "sha256": _digest(file)}
                          for name, file in (("md", md_path), ("sampling", bias_path))}}
    temporary = generation / "publish.json"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


def load_checkpoint(sim, bias, path, *, physical_id):
    """Restore into a fresh configured Simulation with initializer=[]; no force update."""
    if sim._initialized or sim._failed or sim.initializer or bias.runtime.last_step != -1:
        raise ValueError("Restore requires a fresh simulation/runtime and initializer=[]")
    bias.validate(sim)
    target = Path(path).resolve()
    manifest = json.loads(target.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pydyn-pygas-pair-v1":
        raise ValueError("Unknown paired checkpoint schema")
    payloads = {}
    for name in ("md", "sampling"):
        entry = manifest["files"][name]
        file = (target.parent / entry["path"]).resolve()
        if not file.is_relative_to(target.parent) or _digest(file) != entry["sha256"]:
            raise ValueError("Checkpoint path/hash mismatch")
        payloads[name] = torch.load(file, map_location="cpu", weights_only=True)
    md, sampling = payloads["md"], payloads["sampling"]
    if md.get("schema") != "pydyn-pygas-md-v1" or md["signature"] != _signature(sim, physical_id):
        raise ValueError("MD integrator, potential, timestep or context mismatch")
    if md["step"] != manifest["step"] or md["step"] != sampling["last_step"]:
        raise ValueError("Paired checkpoint steps differ")
    restored = State(**_gpu(md["state"]))
    for name, values in md["extensions"].items():
        if name not in _EXTENSIONS:
            raise ValueError(f"Unknown restart extension: {name}")
        restored.register_extension(_EXTENSIONS[name](**_gpu(values)), name=name)
    bias._check_geometry(restored)
    bias.runtime.load_state_dict(sampling)
    sim._execution_plan = None
    sim.state, sim.step_count, sim.time = restored, md["step"], md["time"]
    bias._restore_p = restored.p.copy()
    return sim


class PairedCheckpointWriter:
    """Optional observer. Does not alter PyDyn's existing CheckpointWriter."""
    def __init__(self, bias, path, *, physical_id, interval=100):
        if type(interval) is not int or interval <= 0:
            raise ValueError("checkpoint interval must be positive")
        self.bias, self.path = bias, path
        self.physical_id, self.interval = physical_id, interval

    def __call__(self, sim):
        if sim.step_count % self.interval == 0:
            save_checkpoint(sim, self.bias, self.path, physical_id=self.physical_id)
