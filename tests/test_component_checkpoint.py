"""Component ownership, restart layout, and pickle-free checkpoint regressions."""
from types import SimpleNamespace
import json

import cupy as cp
import numpy as np
import pytest

from pydyn.checkpoint import collect_component_state, restore_component_state, read_component_checkpoint
from pydyn.observers import CheckpointWriter
from pydyn.state import State, NHThermostatExtension, MTTKBarostatExtension


class Counter:
    def __init__(self):
        self.values = {'count': 3, 'array': cp.arange(3, dtype=cp.float64),
                       'nested': ([1], (None, np.int64(2)))}
        self.saved = self.loaded = 0

    def state_dict(self, state, conditions):
        self.saved += 1
        return self.values

    def load_state_dict(self, payload, state, conditions):
        self.loaded += 1
        self.values = payload


def driver():
    sim = SimpleNamespace(
        _initialized=True, _failed=False, _execution_plan=None,
        step_count=4, time=0.0004, dt=0.0001, conditions=object(), hooks=[], updaters=[],
        state=State(r=cp.asarray([[1., 0., 0.]]), p=cp.zeros((1, 3)), m=cp.ones(1),
                    box=cp.eye(3) * 8., atomic_number=cp.asarray([1]), pbc=cp.asarray([True]*3)),
        ensemble=SimpleNamespace(op_list=[]))
    sim.invalidate_caches = lambda: None
    sim._hook_error = lambda error: None
    return sim


def test_aliases_collected_once_and_payload_owns_nested_arrays():
    sim, component = driver(), Counter()
    sim.ensemble.op_list = [(component, 0.5), (component, 0.5)]
    sim.hooks = [component]
    sim.updaters = [component]
    saved = collect_component_state(sim)
    assert component.saved == 1
    descriptor = saved['layout'][1]
    assert descriptor['slots'] == [['operator', '0'], ['operator', '1'], ['hook', '0'], ['updater', '0']]
    component.values['array'][:] = 99
    component.values['nested'][0].append(4)
    np.testing.assert_array_equal(saved['payloads'][1]['array'], np.arange(3))
    assert saved['payloads'][1]['nested'] == ([1], (None, 2))
    restore_component_state(sim, saved)
    assert component.loaded == 1
    saved['payloads'][1]['array'][:] = 7
    np.testing.assert_array_equal(component.values['array'], np.arange(3))


@pytest.mark.parametrize('mutation', ['clock', 'aliases', 'payloads'])
def test_invalid_layout_or_clock_rejected_before_component_load(mutation):
    sim, component = driver(), Counter()
    sim.hooks = [component]
    saved = collect_component_state(sim)
    if mutation == 'clock':
        saved['clock']['step'] += 1
    elif mutation == 'aliases':
        sim.updaters = [component]
    else:
        saved['payloads'].pop()
    with pytest.raises(ValueError, match='mismatch'):
        restore_component_state(sim, saved)
    assert component.loaded == 0 and not sim._failed


def test_incomplete_protocol_and_nonportable_state_are_rejected():
    sim = driver()
    sim.hooks = [SimpleNamespace(state_dict=lambda state, conditions: {})]
    with pytest.raises(TypeError, match='both callable'):
        collect_component_state(sim)
    component = Counter()
    component.values['opaque'] = object()
    sim.hooks = [component]
    with pytest.raises(TypeError, match='Unsupported component state'):
        collect_component_state(sim)


def test_partial_component_load_failure_locks_trajectory():
    class Failing(Counter):
        def load_state_dict(self, payload, state, conditions):
            raise ValueError('restore failed')
    sim, first, second = driver(), Counter(), Failing()
    sim.hooks = [first, second]
    saved = collect_component_state(sim)
    with pytest.raises(ValueError, match='restore failed'):
        restore_component_state(sim, saved)
    assert first.loaded == 1 and sim._failed
    with pytest.raises(RuntimeError):
        restore_component_state(sim, saved)


def test_checkpoint_writer_publishes_matching_verified_component_generation(tmp_path):
    sim = driver()
    sim.hooks = [Counter()]
    path = tmp_path / 'latest.xyz'
    CheckpointWriter(path, components=True).observe(sim)
    manifest_path = tmp_path / 'latest.xyz.components.json'
    saved = read_component_checkpoint(manifest_path)
    assert saved['clock']['step'] == 4
    assert saved['payloads'][1]['nested'] == ([1], (None, 2))
    assert path.exists()
    manifest = json.loads(manifest_path.read_text())
    frame = tmp_path / manifest['files']['frame']['path']
    frame.write_text('tampered')
    with pytest.raises(ValueError, match='path/hash mismatch'):
        read_component_checkpoint(manifest_path)


@pytest.mark.parametrize('kind', ['nhc', 'mttk'])
def test_thermodynamic_extensions_own_restore_all_variables_and_reject_layout(kind):
    if kind == 'nhc':
        extension = NHThermostatExtension(
            Q=cp.ones(3), eta=cp.arange(3, dtype=cp.float64), p_eta=cp.zeros(4),
            t_tau=0.1, tchain=3, reference_target_temp=300, particle_dof=3)
        config = 'tchain'
    else:
        extension = MTTKBarostatExtension(
            W=cp.ones(3), box_p=cp.zeros(3), R=cp.eye(3), xi=cp.ones(3), p_xi=cp.zeros(4),
            components=('x', 'y', 'z'), component_taus=(1., 1., 1.), pressure_dof=3,
            reference_box=cp.eye(3) * 8, reference_volume=cp.asarray(512.),
            reference_target_stress=cp.zeros(3), reference_hydrostatic_pressure=0.,
            reference_deviatoric_sigma=cp.zeros(3))
        config = 'pressure_dof'
    saved = extension.state_dict(None, None)
    for value in vars(extension).values():
        if isinstance(value, cp.ndarray):
            value[...] = 7
    extension.load_state_dict(saved, None, None)
    for name, value in saved.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(cp.asnumpy(getattr(extension, name)), value)
    invalid = dict(saved)
    invalid[config] += 1
    with pytest.raises(ValueError, match='configuration differs'):
        extension.load_state_dict(invalid, None, None)
    invalid = dict(saved)
    name = 'p_eta' if kind == 'nhc' else 'p_xi'
    invalid[name] = np.zeros(2)
    with pytest.raises(ValueError, match='array layout differs'):
        extension.load_state_dict(invalid, None, None)


def test_invalid_chain_mass_is_rejected_without_replacing_any_variables():
    extension = NHThermostatExtension(Q=cp.ones(3), eta=cp.zeros(3), p_eta=cp.zeros(4), tchain=3)
    saved = extension.state_dict(None, None)
    saved['Q'][1] = -1.
    with pytest.raises(ValueError, match='Invalid extension checkpoint values'):
        extension.load_state_dict(saved, None, None)
    cp.testing.assert_array_equal(extension.Q, cp.ones(3))
