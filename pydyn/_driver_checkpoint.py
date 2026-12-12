"""Portable single-file checkpoints for configured PyDyn drivers."""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from numbers import Integral
from pathlib import Path
import tempfile

import numpy as np

from .checkpoint import (
    _CORE_FIELDS, _DRIVER_SCHEMA, _DRIVER_UNITS, _MODEL_STATE_SCHEMA,
    _decode, _encode, _read_driver_metadata, copy_payload,
)


def typename(obj):
    return type(obj).__module__ + "." + type(obj).__qualname__


def config_value(value):
    """Describe built-in thermodynamic settings, including nested schedules."""
    if isinstance(value, Mapping):
        return {name: config_value(item) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [config_value(item) for item in value]
    if hasattr(value, "checkpoint_config"):
        if getattr(value, "checkpoint_stateless", False) is not True:
            raise TypeError(f"Custom context/constraint/schedule {typename(value)} must declare "
                            "checkpoint_stateless to use configuration-only restart")
        return {"type": typename(value), "parameters": copy_payload(value.checkpoint_config())}
    if type(value).__module__ in ("pydyn.context", "pydyn.constraints", "pydyn.schedules"):
        return {"type": typename(value), "parameters": config_value(vars(value))}
    try:
        return copy_payload(value)
    except TypeError as exc:
        raise TypeError(f"Unsupported checkpoint configuration for {typename(value)}") from exc


def require_configuration_match(saved, live):
    """Compare physical real-valued inputs by value while keeping typed slots exact."""
    real_fields = set()
    context = live.get("context")
    if isinstance(context, dict) and context.get("type") == "pydyn.context.SimulationContext":
        real_fields.add("configuration.context.parameters.target_temp")
    if live.get("optimizer") == "pydyn.minimize.fire.FIRE":
        real_fields.update(f"configuration.parameters.{key}" for key in (
            "dt_start", "dt_max", "f_inc", "f_dec", "alpha_start", "f_alpha",
        ))
    require_match(saved, live, real_fields=real_fields)


def require_match(saved, live, field="configuration", *, real_fields=()):
    """Report the first differing setting, including its route/slot."""
    # NPZ metadata stores NumPy scalars as their portable Python equivalents.
    if isinstance(live, np.generic):
        live = live.item()
    if isinstance(saved, dict) and isinstance(live, dict):
        if saved.keys() == live.keys():
            for key in saved:
                require_match(saved[key], live[key], f"{field}.{key}", real_fields=real_fields)
            return
    elif isinstance(saved, (list, tuple)) and type(saved) is type(live):
        if len(saved) == len(live):
            for idx, (a, b) in enumerate(zip(saved, live)):
                require_match(a, b, f"{field}[{idx}]", real_fields=real_fields)
            return
    elif isinstance(saved, np.ndarray) and isinstance(live, np.ndarray):
        if saved.dtype == live.dtype and np.array_equal(saved, live):
            return
    elif field in real_fields and type(saved) in (int, float) and type(live) in (int, float):
        if saved == live:
            return
    elif type(saved) is type(live) and saved == live:
        return
    raise ValueError(f"Checkpoint mismatch at {field}: saved {str(saved)[:160]}, configured {str(live)[:160]}")


def extension_slots(state):
    records = {}
    for name, component in state.iter_extensions():
        if not (callable(getattr(component, "state_dict", None))
                and callable(getattr(component, "load_state_dict", None))):
            raise TypeError(f"Missing checkpoint state export for extension {name} ({typename(component)})")
        records.setdefault(id(component), (component, []))[1].append(name)
    return list(records.values())


def core_payload(state):
    fields = {name: copy_payload(getattr(state, name)) for name in _CORE_FIELDS}
    if fields["pbc"] is not None:
        fields["pbc"] = np.asarray(fields["pbc"])
    return fields


def stage_core(state, saved):
    """Check species, mass, boundary conditions, shapes and dtype before writes."""
    import cupy as cp

    if set(saved) != set(_CORE_FIELDS):
        raise ValueError("Checkpoint core State fields differ")
    result = {}
    for name in _CORE_FIELDS:
        expected = getattr(state, name)
        data = saved[name]
        if expected is None and data is None:
            result[name] = None
            continue
        # Initializers may populate atomic momenta on first startup.
        if name == "p" and expected is None and data is not None:
            expected = state.r
        if name == "pbc" and expected is not None and not isinstance(expected, cp.ndarray):
            expected = np.asarray(expected)
        if (not isinstance(data, np.ndarray) or expected is None
                or expected.shape != data.shape or expected.dtype != data.dtype):
            raise ValueError(f"Checkpoint State.{name} layout differs")
        if name in ("m", "atomic_number", "pbc"):
            require_match(data, copy_payload(expected), f"State.{name}")
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite checkpoint State.{name}")
        if isinstance(expected, cp.ndarray):
            with expected.device:
                result[name] = cp.asarray(data)
        else:
            result[name] = data
    return result


def _write(path, payload):
    target = Path(path)
    arrays = {}
    schema = _MODEL_STATE_SCHEMA if "force_models" in payload else _DRIVER_SCHEMA
    meta = {"schema": schema, "units": _DRIVER_UNITS,
            "driver": payload.pop("driver"), "step": payload.pop("step"),
            "data": _encode(copy_payload(payload), arrays)}
    arrays["metadata"] = np.frombuffer(json.dumps(meta, allow_nan=False).encode("utf8"), np.uint8)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


class CheckpointDriver:
    """Common boundary and file protocol. Each driver owns its integration state."""

    _checkpoint_started = False
    _checkpoint_busy = False
    _checkpoint_ready = False

    _checkpoint_interval = None
    _output_segments = None

    def checkpoint_every(self, interval, path):
        """Replace path after every interval completed global steps or sweeps."""
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval <= 0:
            raise ValueError("Checkpoint interval must be a positive integer")
        self._checkpoint_interval = int(interval)
        self._checkpoint_path = Path(path)

    def _checkpoint_after_step(self):
        if self._checkpoint_interval and self.step_count % self._checkpoint_interval == 0:
            self.save_checkpoint(self._checkpoint_path)

    def _resume_output(self):
        from .observers import _RestoredOutputSegments, initialize_observers
        self._output_segments = _RestoredOutputSegments()
        for observer in self.observers:
            self._output_segments.start(observer)
        for hook in getattr(self, "hooks", ()):
            segment = getattr(hook, "start_output_segment", None)
            if segment is not None:
                segment()
        initialize_observers(self.observers, self._output_segments)

    def save_checkpoint(self, path):
        """Atomically save this completed trajectory boundary to one NPZ."""
        if self._checkpoint_busy or not self._checkpoint_ready or getattr(self, "_failed", False):
            raise RuntimeError("Checkpoint requires a successful complete driver boundary")
        from ._checkpoint_callbacks import callbacks
        adapter = self._checkpoint_adapter()
        layout, components = callbacks(self)
        conditions = getattr(self, "conditions", self.context)
        callback_state = [obj.state_dict(self.state, conditions) for obj in components]
        if any(not isinstance(item, dict) for item in callback_state):
            raise TypeError("Callback state_dict must return a dictionary")
        from .forces.checkpoint import capture_models, collect_model_state
        with capture_models() as models:
            configuration = adapter.configuration(self)
        payload = {"driver": typename(self), "step": self.step_count,
                   "configuration": configuration,
                   "state": core_payload(self.state), "progress": adapter.collect(self),
                   "callbacks": layout, "callback_state": callback_state}
        model_records = collect_model_state(
            models, self._other_model_owners(components), self.state, conditions,
        )
        if model_records:
            payload["force_models"] = model_records
        return _write(path, payload)

    def _other_model_owners(self, callbacks):
        # Registered hooks, updaters, callbacks and extensions already export their state.
        return (*callbacks, *getattr(self, "hooks", ()), *getattr(self, "updaters", ()),
                *(ext for _, ext in self.state.iter_extensions()))

    def restore_checkpoint(self, path):
        """Continue a matching, freshly constructed driver from a disk checkpoint."""
        if self._checkpoint_started or getattr(self, "_initialized", False) or getattr(self, "_failed", False):
            raise RuntimeError("Restore must precede initialize, prepare, step and run")
        with np.load(path, allow_pickle=False) as arrays:
            meta = _read_driver_metadata(arrays)
            require_match(meta["driver"], typename(self), "driver")
            step = meta["step"]
            payload = _decode(meta["data"], arrays)
        adapter = self._checkpoint_adapter()
        from .forces.checkpoint import capture_models, stage_model_state
        with capture_models() as models:
            live_config = adapter.configuration(self)
        require_configuration_match(payload["configuration"], live_config)
        from ._checkpoint_callbacks import callbacks, relative_callback_layout
        layout, components = callbacks(self)
        require_match(relative_callback_layout(payload["callbacks"]),
                      relative_callback_layout(layout), "callbacks")
        states = payload["callback_state"]
        if (not isinstance(states, list) or len(states) != len(components)
                or any(not isinstance(item, dict) for item in states)):
            raise ValueError("Invalid checkpoint callback payloads")
        core = stage_core(self.state, payload["state"])
        model_states = stage_model_state(
            models, self._other_model_owners(components), payload.get("force_models", []),
        )
        adapter.restore(self, step, core, payload["progress"], model_states)
        try:
            self._resume_output()
            conditions = getattr(self, "conditions", self.context)
            for obj, saved in zip(components, states):
                obj.load_state_dict(saved, self.state, conditions)
        except BaseException:
            self._failed = True
            raise
        self._checkpoint_started = self._checkpoint_ready = True
        return self
