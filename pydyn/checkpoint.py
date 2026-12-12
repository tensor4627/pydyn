"""Read atomic frames from driver checkpoints and manage component companions.

The companion format supplements an atomic frame. Restore the matching core
state and clock, configure the same components, then restore their state. It
does not instantiate classes or restore execution plans.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING
import uuid

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms


_DRIVER_SCHEMA = "pydyn-driver-checkpoint-v1"
_MODEL_STATE_SCHEMA = "pydyn-driver-checkpoint-v2"
_CORE_FIELDS = ("r", "p", "m", "atomic_number", "box", "pbc")
_DRIVER_UNITS = {"r": "angstrom", "box": "angstrom", "p": "amu*angstrom/ps",
                 "m": "amu", "time": "ps", "energy": "eV"}


@dataclass(frozen=True, eq=False)
class CheckpointFrame:
    """One completed driver step with independently owned NumPy arrays.

    Positions and cell are in Å, masses in amu, and momenta in amu·Å/ps.
    Fields absent from the saved atomic State remain None.
    """

    step: int
    positions: np.ndarray | None
    atomic_numbers: np.ndarray | None
    masses: np.ndarray | None
    cell: np.ndarray | None
    pbc: np.ndarray | None
    momenta: np.ndarray | None

    @property
    def velocities(self) -> np.ndarray | None:
        """Atomic velocities in Å/ps when both momenta and masses were saved."""
        if self.momenta is None or self.masses is None:
            return None
        return self.momenta / self.masses[:, None]

    def to_atoms(self) -> Atoms:
        """Build an independent ASE structure and convert recorded momenta to ASE units."""
        from ase import Atoms, units

        if self.positions is None or self.atomic_numbers is None:
            raise ValueError("ASE conversion requires saved positions and atomic numbers")
        atoms = Atoms(numbers=self.atomic_numbers, positions=self.positions, masses=self.masses,
                      cell=self.cell, pbc=self.pbc)
        if self.momenta is not None and self.masses is not None:
            atoms.set_momenta(self.momenta / (1000.0 * units.fs))
        return atoms


def _read_driver_metadata(arrays):
    meta = json.loads(arrays["metadata"].tobytes().decode("utf8"))
    if (not isinstance(meta, dict) or meta.get("schema") not in (_DRIVER_SCHEMA, _MODEL_STATE_SCHEMA)
            or meta.get("units") != _DRIVER_UNITS):
        raise ValueError("Unsupported checkpoint schema or units")
    if type(meta.get("step")) is not int or meta["step"] < 0:
        raise ValueError("Invalid checkpoint step")
    return meta


def _encoded_dict(node):
    tag, items = node
    if tag != "dict":
        raise ValueError("Expected a checkpoint dictionary")
    return dict(items)


def read_checkpoint_frame(path: str | os.PathLike[str]) -> CheckpointFrame:
    """Read the shared atomic State and step without loading a driver or force model."""
    with np.load(path, allow_pickle=False) as arrays:
        meta = _read_driver_metadata(arrays)
        state = _encoded_dict(_encoded_dict(meta["data"])["state"])
        fields = {name: _decode(state[name], arrays) for name in _CORE_FIELDS}
    return CheckpointFrame(step=meta["step"], positions=fields["r"],
                           atomic_numbers=fields["atomic_number"], masses=fields["m"],
                           cell=fields["box"], pbc=fields["pbc"], momenta=fields["p"])


def copy_payload(value):
    """Own nested portable values; array snapshots reside on the host."""
    if type(value).__module__.startswith('cupy'):
        import cupy as cp
        if isinstance(value, cp.ndarray):
            value = cp.asnumpy(value)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Component state cannot contain object arrays')
        return value.copy()
    if isinstance(value, np.generic):
        return copy_payload(value.item())
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('Component scalar state must be finite')
        return value
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError('Component state dictionary keys must be strings')
        return {key: copy_payload(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(copy_payload(item) for item in value)
    raise TypeError(f'Unsupported component state: {type(value).__name__}')


def _components(sim):
    candidates = [('ensemble', '0', sim.ensemble)]
    candidates += [('operator', str(index), op)
                   for index, (op, _) in enumerate(getattr(sim.ensemble, 'op_list', ()))]
    candidates += [('extension', name, ext) for name, ext in sim.state.iter_extensions()]
    for kind, items in (('hook', getattr(sim, 'hooks', ())),
                        ('updater', getattr(sim, 'updaters', ()))):
        candidates += [(kind, str(index), item) for index, item in enumerate(items)]
    records, indices = [], {}
    for kind, slot, component in candidates:
        if id(component) in indices:
            records[indices[id(component)]][0]['slots'].append([kind, slot])
            continue
        save = getattr(component, 'state_dict', None)
        load = getattr(component, 'load_state_dict', None)
        if (save is None) != (load is None) or (save is not None and
                (not callable(save) or not callable(load))):
            raise TypeError(f'{type(component).__qualname__} in {kind}[{slot}] must expose both callable state methods')
        descriptor = {'slots': [[kind, slot]],
                      'type': type(component).__module__ + '.' + type(component).__qualname__,
                      'stateful': save is not None}
        indices[id(component)] = len(records)
        records.append((descriptor, component))
    return records


def _clock(sim):
    step, time = sim.step_count, sim.time
    if (type(step) is not int or step < 0 or not math.isfinite(time)
            or not math.isfinite(sim.dt) or sim.dt <= 0):
        raise ValueError('Invalid component checkpoint clock')
    return {'step': step, 'time': float(time), 'dt': float(sim.dt)}


def collect_component_state(sim):
    """Collect each registered object once, retaining all of its slot aliases."""
    if not sim._initialized or sim._failed:
        raise RuntimeError('Component checkpoint needs a successful initialized boundary')
    records = _components(sim)
    payloads = []
    for descriptor, component in records:
        if descriptor['stateful']:
            payload = component.state_dict(sim.state, sim.conditions)
            if not isinstance(payload, dict):
                raise TypeError('Component state_dict must return a dictionary')
            payloads.append(copy_payload(payload))
        else:
            payloads.append(None)
    return {'schema': 'pydyn-components-v1', 'clock': _clock(sim),
            'layout': [descriptor for descriptor, _ in records], 'payloads': payloads}


def restore_component_state(sim, saved, *, model_states=()):
    """Restore configured objects at the same core-state clock, with no class loading.

    Layout/clock errors leave components untouched. A component-load failure
    locks the trajectory because an earlier component may already be restored.
    """
    if sim._failed or getattr(sim, '_execution_plan', None) is not None:
        raise RuntimeError('Restore requires a successful boundary without a prepared plan')
    records = _components(sim)
    layout = [descriptor for descriptor, _ in records]
    if (not isinstance(saved, dict) or set(saved) != {'schema', 'clock', 'layout', 'payloads'}
            or saved['schema'] != 'pydyn-components-v1'
            or saved['clock'] != _clock(sim) or saved['layout'] != layout):
        raise ValueError('Component checkpoint clock or layout mismatch')
    payloads = saved['payloads']
    if not isinstance(payloads, list) or len(payloads) != len(records):
        raise ValueError('Component checkpoint payload count mismatch')
    owned = copy_payload(payloads)
    for (descriptor, _), payload in zip(records, owned):
        if (descriptor['stateful'] and not isinstance(payload, dict)) or (
                not descriptor['stateful'] and payload is not None):
            raise ValueError('Component checkpoint payload type mismatch')
    try:
        before_models, after_models = [], []
        for (descriptor, component), payload in zip(records, owned):
            if descriptor['stateful']:
                # Hooks and embedded MC may evaluate forces while restoring.
                group = after_models if descriptor['slots'][0][0] in ("hook", "updater") else before_models
                group.append((component, payload))
        for component, payload in (*before_models, *model_states, *after_models):
            component.load_state_dict(payload, sim.state, sim.conditions)
        sim.invalidate_caches()
    except BaseException as error:
        sim._hook_error(error)
        sim._failed = True
        raise


def _encode(value, arrays):
    if isinstance(value, np.ndarray):
        key = 'array_' + str(len(arrays))
        arrays[key] = value
        return ['array', key]
    if isinstance(value, dict):
        return ['dict', [[key, _encode(item, arrays)] for key, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_encode(item, arrays) for item in value]]
    return ['scalar', value]


def _decode(node, arrays):
    tag, value = node
    if tag == 'array':
        return copy_payload(arrays[value])
    if tag == 'dict':
        return {key: _decode(item, arrays) for key, item in value}
    if tag in ('tuple', 'list'):
        return (tuple if tag == 'tuple' else list)(_decode(item, arrays) for item in value)
    if tag == 'scalar':
        return copy_payload(value)
    raise ValueError('Unknown component checkpoint value encoding')


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def save_component_checkpoint(sim, filename, *, file_format='extxyz'):
    """Publish a frame/component generation, then update the latest atomic frame."""
    from ase.io import write
    payload = collect_component_state(sim)
    target = Path(filename).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    generation = target.parent / '.pydyn-checkpoints' / target.name / uuid.uuid4().hex
    generation.mkdir(parents=True)
    frame = generation / ('frame' + target.suffix)
    state = generation / 'components.npz'
    arrays = {}
    tree = _encode(payload, arrays)
    arrays['metadata'] = np.frombuffer(json.dumps(tree, allow_nan=False).encode('utf-8'), dtype=np.uint8)
    write(frame, sim.state.to_atoms(), format=file_format, append=False)
    with state.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    manifest = {'schema': 'pydyn-component-companion-v1', 'clock': payload['clock'],
                'files': {name: {'path': str(path.relative_to(target.parent)),
                                 'sha256': _digest(path)}
                          for name, path in (('frame', frame), ('components', state))}}
    publish = generation / 'publish.json'
    with publish.open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    manifest_path = target.with_name(target.name + '.components.json')
    os.replace(publish, manifest_path)
    latest = generation / ('latest' + target.suffix)
    shutil.copyfile(frame, latest)
    os.replace(latest, target)
    return manifest_path


def read_component_checkpoint(path):
    """Read and verify an immutable generation, using NumPy without pickle."""
    target = Path(path).resolve()
    manifest = json.loads(target.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'pydyn-component-companion-v1':
        raise ValueError('Unknown component companion schema')
    files = {}
    for name in ('frame', 'components'):
        entry = manifest['files'][name]
        file = (target.parent / entry['path']).resolve()
        if not file.is_relative_to(target.parent) or _digest(file) != entry['sha256']:
            raise ValueError('Component checkpoint path/hash mismatch')
        files[name] = file
    with np.load(files['components'], allow_pickle=False) as arrays:
        payload = _decode(json.loads(arrays['metadata'].tobytes().decode('utf-8')), arrays)
    if payload['clock'] != manifest['clock']:
        raise ValueError('Component checkpoint clocks differ')
    return payload
