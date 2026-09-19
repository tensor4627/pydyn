"""Exact, provider-local input snapshots and state modification domains."""
from typing import FrozenSet, Optional

ChangedFields = Optional[FrozenSet[str]]
GEOMETRY_FIELDS = frozenset(('r', 'box', 'atomic_number', 'pbc'))
_STATE_ROOTS = GEOMETRY_FIELDS | {'N', 'p', 'm', 'spin', 'mttk_barostat',
                                 'nh_thermostat', 'tspin_nh_thermostat'}
_SPIN_INPUTS = {'spin.vector', 'spin.spins', 'spin.magnitude', 'spin.inv_magnitude'}


def normalize_fields(fields):
    """Unknown paths are conservative; an explicit empty iterable is a no-op."""
    if fields is None or isinstance(fields, str):
        return None
    try:
        fields = frozenset(fields)
    except TypeError:
        return None
    if any(not isinstance(f, str) or f.split('.')[0] not in _STATE_ROOTS for f in fields):
        return None
    return frozenset('spin.configuration' if f in _SPIN_INPUTS else f for f in fields)


def fields_intersect(changed, dependencies):
    changed, dependencies = normalize_fields(changed), normalize_fields(dependencies)
    if changed == frozenset() or dependencies == frozenset():
        return False
    if changed is None or dependencies is None:
        return True
    return any(a == b or a.startswith(b + '.') or b.startswith(a + '.')
               for a in changed for b in dependencies)


def copy_key(value):
    import cupy as cp
    import numpy as np

    if isinstance(value, (cp.ndarray, np.ndarray)):
        return value.copy()
    if isinstance(value, list):
        return [copy_key(v) for v in value]
    if isinstance(value, tuple):
        return tuple(copy_key(v) for v in value)
    if isinstance(value, dict):
        return {k: copy_key(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, bool, int, float, np.generic, type)):
        return value
    raise TypeError('Cache keys must contain scalars, arrays, types, or containers of them')


def exact_equal(left, right):
    import cupy as cp
    import numpy as np

    if isinstance(left, (cp.ndarray, np.ndarray)):
        if type(left) is not type(right) or left.shape != right.shape or left.dtype != right.dtype:
            return False
        if isinstance(left, cp.ndarray):
            return left.device.id == right.device.id and bool(cp.array_equal(left, right))
        return bool(np.array_equal(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact_equal(left[k], right[k]) for k in left)
    return bool(left == right)


def _state_values(state, fields):
    values = {'N': state.N}
    for path in sorted(fields):
        root, *parts = path.split('.')
        if getattr(state, 'has_extension', lambda name: False)(root):
            value = state.get_extension(root, required=True)
            values['type:' + root] = type(value)
        else:
            value = getattr(state, root)
        for part in parts:
            value = getattr(value, part)
        values[path] = value
    return values


class InputSnapshot:
    """Only declared inputs are copied, including metadata and parameters."""
    def __init__(self, state, context, state_fields, context_fields, parameters):
        self.state_fields = frozenset(state_fields)
        self.context_fields = frozenset(context_fields)
        self.values = copy_key(self._values(state, context, parameters))

    def _values(self, state, context, parameters):
        return (_state_values(state, self.state_fields),
                {f: getattr(context, f) for f in sorted(self.context_fields)}, parameters)

    def matches(self, state, context, state_fields, context_fields, parameters):
        if self.state_fields != frozenset(state_fields) or self.context_fields != frozenset(context_fields):
            return False
        if self.state_fields == GEOMETRY_FIELDS and not self.context_fields:
            old, _, old_parameters = self.values
            if not exact_equal(old_parameters, parameters) or not exact_equal(old['pbc'], state.pbc):
                return False
            from ._geometry_cache import geometry_equal
            equal = geometry_equal(old, state)
            if equal is not None:
                return equal
        return exact_equal(self.values, self._values(state, context, parameters))


def neighbor_parameter_key(neighbor):
    return (id(neighbor), getattr(neighbor, 'cutoff', getattr(neighbor, 'rc', None)),
            getattr(neighbor, 'list_type', None))
