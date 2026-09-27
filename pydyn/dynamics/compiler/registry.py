"""Explicit static pointwise contracts; registration never compiles user text."""
from dataclasses import dataclass
from .ir import PointwiseProgram


@dataclass(frozen=True)
class OperatorRegistration:
    operator_type: type
    program: PointwiseProgram
    apply: object


_REGISTRY = {}


def register_pointwise(operator_type, program):
    """Register an exact class with a static state-only numerical definition.

    The caller guarantees equivalence to apply for every instance. Instance
    parameters are deliberately unsupported: encode constants in the immutable
    program or use PointwiseOp. Subclasses do not inherit registrations.
    Re-registering invalidates prepared plans for this class.
    """
    from ..ensembles.base import Operator
    if not isinstance(operator_type, type) or not issubclass(operator_type, Operator):
        raise TypeError('Expected an Operator class')
    if type(program) is not PointwiseProgram or 'force' in program.reads:
        raise ValueError('Registration requires a state-only PointwiseProgram')
    if (set(operator_type.modifies or ()) != set(program.writes)
            or operator_type.required_properties != ()
            or operator_type.required_extensions != ()
            or operator_type.planning_mode != 'read_then_write'):
        raise ValueError('Operator effects must match the registered program')
    entry = OperatorRegistration(operator_type, program, operator_type.apply)
    _REGISTRY[operator_type] = entry
    return entry


def registration(op):
    return _REGISTRY.get(type(op))


def registered_program(op):
    entry = registration(op)
    if entry is None:
        return None
    if (getattr(op.apply, '__func__', op.apply) is not entry.apply
            or any(k in vars(op) for k in ('apply', 'modifies', 'required_properties',
                                           'required_extensions', 'planning_mode'))
            or set(op.modifies or ()) != set(entry.program.writes)
            or op.required_properties != () or op.required_extensions != ()
            or op.planning_mode != 'read_then_write'):
        return None
    return entry.program
