"""Partition op_list by effects, never by an ensemble name or fixed sequence."""
from ..ensembles.base import PositionOp, MomentumOp, _POINTWISE_ORIGINALS
from .operators import PointwiseOp, _ORIGINAL_APPLY, _ORIGINAL_MODIFIES
from .ir import Expr, PointwiseProgram, Store, field, timestep, fma

_POSITION_APPLY, _MOMENTUM_APPLY, _MOMENTUM_FORCES = _POINTWISE_ORIGINALS


def configuration_key(op):
    from .registry import registration
    entry = registration(op)
    if entry is not None:
        from .registry import registered_program
        return id(entry), entry.program, registered_program(op) is not None
    # Inspect immutable data only; do not invoke user lowering code every step.
    if type(op) is PointwiseOp:
        return op.program, op.label, id(type(op).modifies)
    from ..ensembles.spin import SIBSpinOp
    if type(op) is SIBSpinOp:
        from ..ensembles import spin
        from .._execution import function
        return op.alpha_t, op.drift_base, id(function(op.calc_omega)), id(spin.sib_transform)
    from ..ensembles.nvt import BerendsenTemperatureOp
    if type(op) is BerendsenTemperatureOp:
        return op._MIN_SCALE, op._MAX_SCALE
    return None


def lower(op, *, resident=False):
    from .._execution import function, trusted_evaluator
    from .registry import registration, registered_program
    if registration(op) is not None:
        program = registered_program(op)
        return program, None if program is not None else "Registered implementation/effects changed"
    if any(name in vars(op) for name in ('apply', 'planning_mode', 'modifies',
                                          'required_properties', 'required_extensions')):
        return None, 'Overridden implementation/metadata: Python boundary'
    if type(op) in (PositionOp, MomentumOp):
        from ...forces.properties import FORCES
        expected = (('r',), ()) if type(op) is PositionOp else (('p',), (FORCES,))
        if (op.modifies, op.required_properties) != expected or op.required_extensions != () or op.planning_mode != 'read_then_write':
            return None, 'Overridden built-in effect metadata: Python boundary'
    if type(op) is PositionOp and function(op.apply) is _POSITION_APPLY:
        return PointwiseProgram((Store('r', field('r') + timestep()*field('p')/field('m')),)), None
    if (type(op) is MomentumOp and function(op.apply) is _MOMENTUM_APPLY
            and function(op._apply_forces) is _MOMENTUM_FORCES):
        if not trusted_evaluator(op.force_evaluator, resident=resident):
            return None, 'Unknown force provider: original checked Python boundary'
        # Match the original FP64 ElementwiseKernel contraction and host scale.
        return PointwiseProgram((Store('p', fma(Expr('parameter', ('kick',)), field('force'), field('p'))),)), None
    if type(op) is PointwiseOp and function(op.apply) is _ORIGINAL_APPLY:
        if (type(op).modifies is not _ORIGINAL_MODIFIES or op.required_properties != ()
                or op.required_extensions != () or op.planning_mode != 'read_then_write'):
            return None, 'Overridden pointwise effect metadata: Python boundary'
        if type(op.program) is not PointwiseProgram or 'force' in op.program.reads:
            raise ValueError('Invalid PointwiseOp program')
        return op.program, None
    return None, 'No pointwise lowering: preserve original operator/requests/notifications'


def compile_regions(sim, planned):
    from .codegen import CompiledRegion, supported
    from ...forces.properties import FORCES
    lowered = [lower(op) for op, _ in sim.ensemble.op_list]
    regions, report = {}, []
    index = 0
    while index < len(lowered):
        program, reason = lowered[index]
        op = sim.ensemble.op_list[index][0]
        if program is None or not supported(sim.state):
            report.append({'operator_indices': [index], 'operators': [type(op).__name__],
                           'kind': 'boundary', 'reason': reason or 'Unsupported current layout/aliasing'})
            index += 1
            continue
        start = index
        programs = [program]
        reason = 'End of operator list'
        while index + 1 < len(lowered):
            next_program, _ = lowered[index + 1]
            # Every geometry notification remains at its original boundary,
            # including trusted hooks. Opaque force requests are never hoisted.
            if sim.hooks and 'r' in programs[-1].writes:
                reason = 'Geometry notification boundary'; break
            if next_program is None:
                reason = 'External/opaque operator boundary'; break
            if planned[index + 1].requests or 'force' in next_program.reads:
                reason = 'Force/property request boundary'; break
            if len(programs) >= 8 or sum(p.operation_count for p in programs) + next_program.operation_count > 96:
                reason = 'Conservative code-size budget'; break
            programs.append(next_program)
            index += 1
        entries = tuple(sim.ensemble.op_list[start:index + 1])
        times = tuple(sim.dt * scale for _, scale in entries)
        compiled = CompiledRegion(programs)
        compiled.warmup()

        def bind(entries, times, compiled):
            first = entries[0][0]
            needs_force = compiled.needs_force
            def apply(state, context, unused_dt):
                force = None
                if needs_force:
                    force = first.force_evaluator.compute(state, context, properties=[FORCES])[FORCES]
                if not supported(state, force):
                    # Only before any region write; consume an existing force
                    # exactly once instead of replaying its provider call.
                    for offset, ((operator, _), dt) in enumerate(zip(entries, times)):
                        if offset == 0 and needs_force:
                            operator._apply_forces(state, context, dt, force)
                        else:
                            operator.apply(state, context, dt)
                    return
                compiled.launch(state, times, force)
            apply.compiled_region = compiled
            return apply

        apply = bind(entries, times, compiled)
        writes = frozenset().union(*(p.writes for p in programs))
        regions[start] = (apply, len(programs), writes)
        report.append({
            'operator_indices': list(range(start, index + 1)),
            'operators': [getattr(operator, 'label', type(operator).__name__) for operator, _ in entries],
            'kind': 'fused_kernel' if len(programs) > 1 else 'standalone_kernel',
            'reads': sorted(set().union(*(p.reads for p in programs))),
            'writes': sorted(writes), 'reason': reason,
            'precision': 'FP64 explicit round-to-nearest; FMA only where declared',
            'kernel_hash': compiled.digest, 'cuda_source': compiled.source,
        })
        index += 1
    return regions, report
