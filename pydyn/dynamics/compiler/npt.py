"""Lower built-in atomic MD operators to an ordered native program.

This is an effect-bearing execution IR: global reductions and force requests
remain explicit nodes. It does not recognize a ten-operator ensemble pattern.
"""
from dataclasses import dataclass
import math
from ..ensembles import npt, nhc, base, nvt

# Values are versioned with ResidentProgram.configure_plan (ABI 4).
BAROSTAT, THERMOSTAT, DRIVE, MOMENTUM, POSITION, BOX, FORCE, GEOMETRY, POINTWISE, ATOMIC_POSITION, ATOMIC_MOMENTUM, BERENDSEN = range(12)
_TYPES = {nhc.MTTKNPTBarostatOp: BAROSTAT, nhc.NoseHooverChainThermostatOp: THERMOSTAT,
          npt.BoxMomentumOp: DRIVE, npt.MomentumOp: MOMENTUM,
          npt.PositionOp: POSITION, npt.BoxOp: BOX}
_ORIGINALS = {**npt._COMPILER_ORIGINALS, **nhc._COMPILER_ORIGINALS}
_MOMENTUM_FORCES = npt._COMPILER_MOMENTUM_FORCES
_NAMES = ('pressure_chain', 'thermostat', 'pressure_drive', 'momentum', 'position',
          'box', 'force_request', 'geometry_changed', 'pointwise',
          'atomic_position', 'atomic_momentum', 'berendsen')

@dataclass(frozen=True)
class Instruction:
    kind: int
    indices: tuple
    dt: float = 0.

    def report(self):
        return dict(kind=_NAMES[self.kind], operator_indices=list(self.indices),
                    dt=self.dt)


def pressure_config(sim):
    """Derive pressure resources from actual nodes, not an ensemble label."""
    for op, _ in sim.ensemble.op_list:
        if type(op) in (nhc.MTTKNPTBarostatOp,npt.BoxMomentumOp,npt.MomentumOp,npt.PositionOp,npt.BoxOp):
            return op.config
    return None


def lower_program(sim):
    """Return a complete program or an explicit unsupported-boundary reason."""
    from .._execution import function, trusted_evaluator
    from .._execution_adapters import resident_hooks_are_trusted
    from .._npt_fusion import supported
    from .._evaluator_routes import resident_evaluator
    evaluator, reason = resident_evaluator(sim.ensemble)
    if reason:
        return None, reason
    config = pressure_config(sim)
    chain = sim.state.get_extension('mttk_barostat')
    if config is not None and (chain is None or not supported(config, sim.state, chain)):
        return None, 'Native operator plan requires supported normal-only FP64 NPT state'
    if not trusted_evaluator(evaluator, resident=True) or not resident_hooks_are_trusted(evaluator, sim.hooks):
        return None, 'Unknown force or geometry callback: Python execution boundary'
    from ..ensembles.barostat import _COMPILER_METHODS
    if config is not None and any(function(getattr(config,k)) is not v for k,v in _COMPILER_METHODS.items()):
        return None, 'Overridden barostat semantics retain original operator execution'
    entries = sim.ensemble.op_list
    if not entries or len(entries) > 128:
        return None, 'Native operator plan supports 1..128 declared operators'
    import cupy as cp
    arrays = [sim.state.r,sim.state.p,sim.state.m,sim.state.box]
    if chain is not None:
        arrays.extend(getattr(chain,k) for k in ('xi','p_xi','R','box_p','W'))
    thermal = sim.state.get_extension('nh_thermostat')
    if thermal is not None:
        arrays.extend(getattr(thermal,k) for k in ('eta','p_eta','Q'))
    if any(type(a) is not cp.ndarray or a.dtype != cp.float64 or not a.flags.c_contiguous
           or a.device.id != cp.cuda.runtime.getDevice() for a in arrays):
        return None, 'Native operator plan requires contiguous FP64 device state and chains'
    spans = sorted((a.data.ptr,a.data.ptr+a.nbytes) for a in arrays)
    if any(left[1] > right[0] for left,right in zip(spans,spans[1:])):
        return None, 'Aliased state/chain storage retains original operator execution'
    lowered = []
    for i, (op, scale) in enumerate(entries):
        cls = type(op)
        if type(scale) not in (int, float) or not math.isfinite(scale) or not math.isfinite(sim.dt*scale):
            return None, f'Operator {i}: unsupported time coefficient'
        from .operators import PointwiseOp
        from .registry import registration
        if cls in (PointwiseOp, base.PositionOp, base.MomentumOp) or registration(op) is not None:
            from .planner import lower
            program, reason = lower(op, resident=True)
            if program is None:
                return None, f'Operator {i}: {reason}'
            kind = {base.PositionOp: ATOMIC_POSITION, base.MomentumOp: ATOMIC_MOMENTUM}.get(cls, POINTWISE)
            if hasattr(op, "force_evaluator") and op.force_evaluator is not evaluator:
                return None, f"Operator {i}: different force routing"
            lowered.append(Instruction(kind, (i,), sim.dt*scale))
            continue
        if cls is nvt.BerendsenTemperatureOp:
            if (function(op.apply), op.modifies, op.required_properties, op.required_extensions,
                    op.planning_mode, op._MIN_SCALE, op._MAX_SCALE) != nvt._COMPILER_BERENDSEN:
                return None, f'Operator {i}: overridden Berendsen implementation'
            from ..._validation import _validate_positive_real
            _validate_positive_real(op.t_tau, 't_tau')
            _validate_positive_real(sim.conditions.target_temp, 'target_temp')
            lowered.append(Instruction(BERENDSEN, (i,), sim.dt*scale))
            continue
        if cls not in _TYPES:
            return None, f'Operator {i}: no native NPT lowering for {cls.__name__}'
        if (function(op.apply), op.modifies, op.required_properties,
                op.required_extensions, op.planning_mode) != _ORIGINALS[cls]:
            return None, f'Operator {i}: overridden implementation or effect metadata'
        if hasattr(op, 'config') and op.config is not config:
            return None, f'Operator {i}: different barostat configuration'
        if hasattr(op, 'force_evaluator') and op.force_evaluator is not evaluator:
            return None, f'Operator {i}: different force routing'
        kind = _TYPES[cls]
        if kind in (BAROSTAT, DRIVE, MOMENTUM, POSITION, BOX) and config is None:
            return None, f"Operator {i}: missing barostat configuration"
        if kind == MOMENTUM and function(op._apply_forces) is not _MOMENTUM_FORCES:
            return None, f'Operator {i}: overridden force application'
        if kind in (BAROSTAT, THERMOSTAT):
            originals = nhc._NATIVE_CHAIN_ORIGINALS[cls]
            if any(function(getattr(op, k, None)) is not v for k,v in originals.items()):
                return None, f'Operator {i}: overridden chain implementation'
            loops, length = (op.ploop, op.pchain) if kind == BAROSTAT else (op.tloop, op.tchain)
            if any(type(v) is not int or not 1 <= v <= 1024 for v in (loops, length)):
                return None, f'Operator {i}: unsupported chain dimensions'
            if kind == BAROSTAT and any(getattr(chain,k).shape != (length+1,) for k in ('xi','p_xi','R')):
                return None, f'Operator {i}: pressure chain layout mismatch'
            if kind == THERMOSTAT:
                # Same validation as the original operator, without evolving data.
                op._validate_target_temperature(sim.conditions)
                op._validate_runtime_domain(sim.state)
                thermal = sim.state.get_extension(op.thermostat_descriptor, required=True)
                expected = op._make_extension(Q=None,eta=None,p_eta=None,context=sim.conditions,
                                              dof=op._degrees_of_freedom(sim.state,sim.conditions))
                if type(thermal) is not type(expected) or not thermal.configure_same_as(expected):
                    return None, f'Operator {i}: thermostat configuration mismatch'
                op._validate_chain_structure(thermal)
                if op.thermostat_descriptor != 'nh_thermostat':
                    return None, f'Operator {i}: custom thermostat state'
        lowered.append(Instruction(kind, (i,), sim.dt*scale))
    program = []
    current_force = False
    for node in lowered:
        # Force calls are explicit in the program; exact geometry still decides
        # whether the provider can reuse its result at runtime.
        if node.kind in (DRIVE, MOMENTUM, ATOMIC_MOMENTUM) and not current_force:
            program.append(Instruction(FORCE, node.indices))
            current_force = True
        program.append(node)
        writes_position = (node.kind == POINTWISE and
                           'r' in lower(entries[node.indices[0]][0], resident=True)[0].writes)
        if node.kind in (POSITION, BOX, ATOMIC_POSITION) or writes_position:
            program.append(Instruction(GEOMETRY, node.indices))
            current_force = False
    if not current_force:
        return None, 'Final geometry must be followed by an original force request before commit'
    return tuple(program), None


def prepare(plan, sim):
    """Install full native dispatch only after every operator is supported."""
    instructions, reason = lower_program(sim)
    if instructions is None:
        plan.fallbacks.append(reason)
        # An old fixed-pattern route must not bypass this eligibility rejection.
        plan.block_legacy_device = True
        return False
    from .._resident_execution import native_support, compile_resident
    reason = native_support(sim, instructions)
    if reason:
        plan.fallbacks.append(reason)
        return False
    from .._native_execution import load_native
    module = load_native()
    import importlib.util
    if module is None or importlib.util.find_spec('pydyn.dynamics._native_device') is None:
        plan.fallbacks.append('Native operator plan requires optional current-environment extensions')
        return False
    from .. import _native_device
    if getattr(_native_device, 'operator_plan_abi', None) != 4:
        raise RuntimeError('Native operator-plan ABI mismatch; rebuild the device extensions')
    from .._resident_state import ResidentState
    from .._device_execution import ResidentThermostatGraph
    import cupy as cp
    plan.native_operator_program = instructions
    plan.resident_state = ResidentState(sim.state)
    plan.device_executors = []
    # All supported thermal nodes use the same runtime dof/temperature/units.
    parameters = cp.asarray([3.*sim.state.N, .026, 1.], dtype=cp.float64)
    try:
        for node in instructions:
            if node.kind != THERMOSTAT:
                continue
            op = sim.ensemble.op_list[node.indices[0]][0]
            times = [c*node.dt/op.tloop for _ in range(op.tloop) for c in nhc.FOURTH_ORDER_COEFFS]
            graph = ResidentThermostatGraph(module, sim.state,
                sim.state.get_extension(op.thermostat_descriptor,required=True),op.tchain,times,
                parameters=parameters)
            graph.operator_index = node.indices[0]
            plan.device_executors.append(graph)
        plan.resident_execution, reason = compile_resident(sim, plan)
        if plan.resident_execution is None:
            raise RuntimeError(reason)
    except BaseException:
        plan.resident_state.close()
        raise
    from .._resident_execution import observer_interval
    plan.execution_type = 'hybrid' if any(observer_interval(o) is None for o in sim.observers) else 'resident'
    plan.backend = 'device'
    plan.native_executor = None
    plan.chain_executors = ()
    plan.buffer_bytes = (plan.resident_state.buffer_bytes + plan.resident_execution.buffer_bytes
                         + sum(x.buffer_bytes for x in plan.device_executors))
    plan.operator_compilation = []
    for node in instructions:
        report = node.report()
        report["operators"] = [type(sim.ensemble.op_list[i][0]).__name__ for i in node.indices]
        if node.kind in (POINTWISE, ATOMIC_POSITION, ATOMIC_MOMENTUM):
            region = plan.resident_execution.pointwise_segments[node.indices[0]].region
            report.update(kernel_hash=region.digest, cuda_source=region.source,
                          reads=sorted(region.programs[0].reads), writes=sorted(region.programs[0].writes))
        plan.operator_compilation.append(report)
    plan.captured = [g.label for g in plan.device_executors] + (['Pressure-drive reductions'] if plan.resident_execution.drive_segments else []) + [
        plan.resident_execution.hotpp.label if plan.resident_execution.hotpp else 'NEP result reductions'] + [
        f'Pointwise operator {i}: native graph node' for i in plan.resident_execution.pointwise_segments]
    plan.optimized = ['Compiled native operator program from op_list',
                      'Native CUDA operator-plan executor',
                      'Native integration with explicit force/geometry boundaries',
                      plan.resident_execution.sampling_implementation]
    plan.fallbacks = []
    return True
