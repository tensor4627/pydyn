"""Instance-local, explicitly prepared operator execution (no state validity cache)."""
from contextlib import ExitStack
from ..forces.planning import compile_force_plan, plan_signature
from .ensembles.base import Ensemble


def function(value):
    return getattr(value, '__func__', value)


def configuration(value):
    from .ensembles.barostat import BarostatConfig
    if type(value) is BarostatConfig:
        return (id(value), value.components, value.couple, value.component_taus,
                tuple((k, id(v)) for k, v in sorted(vars(value).items()) if callable(v)),
                tuple(id(function(getattr(value,k))) for k in ('rate_tensor','component_values','coupled_values')))
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(configuration(v) for v in value)
    return id(value)


def layout(value):
    if not hasattr(value, 'shape') or not hasattr(value, 'dtype'):
        return type(value)
    return (type(value), value.shape, str(value.dtype), getattr(value, 'strides', None),
            getattr(getattr(value, 'device', None), 'id', None))


def state_layout(state):
    fields = tuple((k, layout(getattr(state, k, None))) for k in
                   ('r', 'p', 'box', 'm', 'atomic_number', 'pbc'))
    extensions = tuple((k, type(v), tuple((name, layout(a)) for name, a in
                       sorted(vars(v).items()) if hasattr(a, 'shape')))
                       for k, v in sorted(getattr(state, '_extensions', {}).items()))
    return state.N, fields, extensions


def callback_key(obj):
    import inspect
    return (id(obj), tuple((name, id(inspect.getattr_static(obj, name, None))) for name in
            ('apply', 'update', '__call__', 'before_step', 'after_step', 'geometry_changed')))


def observer_key(observer):
    from ..observers import CallbackObserver, scheduled_interval
    registration = None
    if type(observer) is CallbackObserver:
        registration = (callback_key(observer.callback),
                        id(function(observer.observe)), observer.interval)
    return callback_key(observer), scheduled_interval(observer), registration


def evaluator_key(evaluator):
    if evaluator is None:
        return None
    registry = getattr(evaluator, 'registry', None)
    routes = None if registry is None else (
        id(registry), id(registry.default_model),
        tuple((k, id(v), id(function(v.compute))) for k, v in sorted(registry._providers.items())),
        id(function(getattr(registry.default_model, 'compute', None))))
    return (id(evaluator), id(function(evaluator.compute)),
            id(function(getattr(evaluator, 'planned_requests', None))), routes,
            id(getattr(evaluator, 'bias', None)),
            evaluator_key(evaluator.base) if hasattr(evaluator, 'base') else None)


def trusted_evaluator(evaluator):
    if evaluator is None:
        return True
    import sys
    from ..forces.evaluator import ForceEvaluator
    module = sys.modules.get('pydyn.sampling.integrations.pydyn')
    if module is not None and type(evaluator) is module.BiasedForceEvaluator:
        return 'compute' not in vars(evaluator) and trusted_hook(evaluator.bias) and trusted_evaluator(evaluator.base)
    if type(evaluator) is not ForceEvaluator or 'compute' in vars(evaluator):
        return False
    registry = evaluator.registry
    providers = [registry.default_model, *registry._providers.values()]
    classes = tuple(getattr(sys.modules.get('pydyn.forces.'+m), name, None) for m, name in
                    [('nep_force','NEPForceModel'),('emt_force','EMTForceModel')])
    return all(p is None or (type(p) in classes and 'compute' not in vars(p)) for p in providers)


def signature(sim):
    from .ensembles.nhc import _NATIVE_CHAIN_METHOD_NAMES, FOURTH_ORDER_COEFFS
    from .compiler.planner import configuration_key
    ops = sim.ensemble.op_list
    return (id(sim.ensemble), id(function(sim.ensemble.step)), sim.dt, tuple(FOURTH_ORDER_COEFFS),
            id(function(sim.context.resolve)), id(function(getattr(sim.context,"get_temperature",None))),
            id(function(getattr(sim.context,"particle_dof",None))),
            plan_signature(ops), tuple((configuration_key(op), id(function(op.apply)), id(function(getattr(op, '_apply_forces', None))),
                evaluator_key(getattr(op, 'force_evaluator', None)),
                tuple(id(function(getattr(op,name,None))) for name in _NATIVE_CHAIN_METHOD_NAMES),
                tuple((k, configuration(getattr(op, k, None))) for k in
                      ('config', 't_tau', 'tchain', 'tloop', 'pchain', 'ploop', 'thermostat_descriptor')))
                for op, _ in ops),
            tuple(callback_key(h) for h in sim.hooks),
            tuple(callback_key(u) for u in sim.updaters),
            tuple(observer_key(o) for o in sim.observers),
            tuple(callback_key(c) for c in sim.context.constraints), state_layout(sim.state))


def trusted_hook(hook):
    # Public/custom hooks are barriers even when they inherit a built-in class.
    import sys
    module = sys.modules.get('pydyn.sampling.integrations.pydyn')
    cls = getattr(module, 'PyGASForceModel', None)
    return cls is not None and type(hook) is cls and not any(
        name in vars(hook) for name in ('before_step', 'after_step', 'geometry_changed'))


def trusted_operator(op):
    from .ensembles import npt, nhc, base
    if type(op) in nhc._NATIVE_CHAIN_ORIGINALS:
        if any(function(getattr(op,name,None)) is not original for name,original in nhc._NATIVE_CHAIN_ORIGINALS[type(op)].items()):
            return False
    return type(op) in (npt.BoxMomentumOp, npt.MomentumOp, npt.PositionOp, npt.BoxOp,
                       nhc.MTTKNPTBarostatOp, nhc.NoseHooverChainThermostatOp,
                       base.PositionOp, base.MomentumOp) and 'apply' not in vars(op)


def compile_executor(nodes, validate):
    """Bind a bounded straight-line call sequence; user text never enters code.

    Nested with statements preserve request lifetime/unwinding. Empty requests
    need no context manager. Opaque boundaries still invoke full validation.
    """
    if len(nodes) > 128 or sum(len(node[2]) for node in nodes) > 128:
        return None
    namespace = {'validate': validate}
    lines = ['def execute(state, context, dt):']
    for index, (apply, scale, requests, geometry, callbacks, opaque) in enumerate(nodes):
        namespace[f'apply_{index}'] = apply
        namespace[f'scale_{index}'] = scale
        scopes = []
        for request_index, (evaluator, properties) in enumerate(requests.items()):
            name = f'request_{index}_{request_index}'
            namespace[name] = evaluator.planned_requests
            namespace[name+'_properties'] = properties
            scopes.append(f'{name}(state, {name}_properties)')
        indent = '    '
        if scopes:
            lines.append(indent + 'with ' + ', '.join(scopes) + ':')
            indent += '    '
        lines.append(indent + f'apply_{index}(state, context, dt * scale_{index})')
        if opaque:
            lines.append('    validate()')
        namespace[f'geometry_{index}'] = geometry
        for callback_index, callback in enumerate(callbacks):
            name = f'callback_{index}_{callback_index}'
            namespace[name] = callback
            lines.append(f'    {name}(state, context, geometry_{index})')
            if not trusted_hook(getattr(callback, '__self__', None)):
                lines.append('    validate()')
    lines += ['    for constraint in context.constraints:',
              '        constraint.apply(state, context)', '        validate()']
    source = '\n'.join(lines) + '\n'
    exec(compile(source, '<pydyn prepared execution>', 'exec'), namespace)
    return namespace['execute']


class ExecutionPlan:
    def __init__(self, sim, *, backend="auto"):
        self.resident_state = None
        self.resident_execution = None
        self.execution_type = "fallback"
        self.backend = "auto"
        self.captured = []
        self.buffer_bytes = 0
        self.device_executors = []
        self.sim = sim
        self.expected = signature(sim)
        self.generic = function(sim.ensemble.step) is not Ensemble.step
        self.nodes = []
        self.hook_calls = {
            name: tuple((getattr(h, name), not trusted_hook(h)) for h in sim.hooks
                        if callable(getattr(h, name, None)))
            for name in ('before_step', 'after_step')
        }
        self.optimized = []
        self.fallbacks = []
        self.operator_compilation = []
        self.compiler_regions = {}
        if self.generic:
            self.fallbacks.append('Custom ensemble.step: original execution retained')
            return
        if backend == "device":
            from .compiler.npt import prepare
            if prepare(self, sim):
                return
            from ._hybrid_execution import prepare as prepare_hybrid
            if prepare_hybrid(self, sim):
                return
            if getattr(self, "block_legacy_device", False):
                backend = "auto"
        planned = compile_force_plan(sim.ensemble.op_list)
        from ._npt_fusion import compile_fragment
        fused = (None if getattr(self, "block_legacy_device", False) else
                 compile_fragment(sim, resident=True) if backend == "device" else compile_fragment(sim))
        self.native_executor = getattr(fused, "native_executor", None)
        native_nodes = getattr(fused, "native_nodes", {})
        if backend == "device" and self.native_executor is not None:
            from ._resident_state import ResidentState
            self.resident_state = ResidentState(sim.state)
            self.execution_type = "hybrid"
            from ._device_execution import compile_nodes
            replacements, self.device_executors = compile_nodes(sim, native_nodes)
            native_nodes.update(replacements)
            self.captured = [e.label for e in self.device_executors]
            self.buffer_bytes = self.resident_state.buffer_bytes + sum(e.buffer_bytes for e in self.device_executors)
            self.backend = "device" if self.captured else "auto"
            if not self.captured:
                self.fallbacks.append("Device graphs require supported built-in native NPT chains")
            self.optimized.extend(self.captured)
            if self.captured:
                self.fallbacks.extend((
                    "Affine/barostat fragments retain existing single-launch native kernels",
                    "Force, neighbor, sampling and validation boundaries retain existing dispatch"))
        self.chain_executors = tuple(node.chain_executor for node in native_nodes.values() if hasattr(node,"chain_executor"))
        if self.chain_executors:
            self.optimized.append("Native complete NPT thermostat/barostat chain loops")
        if native_nodes:
            self.optimized.append("Native CUDA NPT affine executor (momentum/position, box, momentum)")
        elif fused is not None:
            self.fallbacks.append("Native NPT extension unavailable or fragment unsupported: CuPy fusion retained")
        from .compiler.planner import compile_regions
        self.compiler_regions, self.operator_compilation = compile_regions(sim, planned)
        index = 0
        while index < len(planned):
            op, scale = sim.ensemble.op_list[index]
            changed = getattr(op, 'modifies', None)
            geometry = frozenset({'r', 'box'} if changed is None else {'r', 'box'}.intersection(changed))
            count = 1
            apply = native_nodes.get(index, op.apply)
            if fused is not None and index == 3:
                apply = fused
                geometry = frozenset({'r'})
                count = 2
                self.optimized.append('NPT momentum half-step + position full-step')
            elif index in self.compiler_regions:
                apply, count, changed = self.compiler_regions[index]
                geometry = frozenset({'r', 'box'}.intersection(changed))
                self.optimized.append(f'IR-generated CUDA region: operators {index}..{index + count - 1}')
            callbacks = tuple(getattr(h, 'geometry_changed') for h in sim.hooks
                              if geometry and callable(getattr(h, 'geometry_changed', None)))
            opaque = index not in self.compiler_regions and (
                not trusted_operator(op) or not trusted_evaluator(getattr(op, 'force_evaluator', None)))
            self.nodes.append((apply, scale, planned[index].requests, geometry, callbacks, opaque))
            if not trusted_operator(op) and index not in self.compiler_regions:
                self.fallbacks.append(type(op).__name__ + ': opaque Python operator')
            index += count
        compiled = compile_executor(self.nodes, self.validate)
        if compiled is not None:
            self.execute = compiled
            self.optimized.append('Generated fixed operator call sequence')
        else:
            self.fallbacks.append('Large operator/request sequence: interpreted dispatch retained')
        if self.resident_state is not None and len(self.device_executors) == 2:
            from ._resident_execution import compile_resident
            self.resident_execution, reason = compile_resident(sim, self)
            if self.resident_execution is not None:
                from ._resident_execution import observer_interval
                self.execution_type = ('hybrid' if any(observer_interval(o) is None
                    for o in sim.observers) else 'resident')
                self.captured.extend(['Resident kinetic virial and pressure drive (two stages)',
                                      'Resident NEP energy/virial reduction'])
                self.buffer_bytes += self.resident_execution.buffer_bytes
                self.optimized.extend(['Native resident NPT/NEP/static-sampling run loop',
                                       self.resident_execution.sampling_implementation])
                self.fallbacks = []
            else:
                self.fallbacks.append(reason)
        self.optimized.insert(0, 'Prepared force requests and operator dispatch')
        if fused is None:
            self.fallbacks.append('NPT fusion unavailable for this sequence/configuration/hooks/storage')

    def validate(self):
        if signature(self.sim) != self.expected:
            raise RuntimeError('Prepared simulation structure/layout changed; call prepare() again')
        if self.resident_state is not None:
            if self.sim.state is not self.resident_state.state:
                raise RuntimeError("Prepared state object changed; call prepare() again")
            self.resident_state.rebind()
        if self.resident_execution is not None:
            self.resident_execution.validate()
        if getattr(self, "hybrid_execution", None) is not None:
            self.hybrid_execution.validate()

    def execute(self, state, context, dt):
        if self.generic:
            if self.sim.hooks:
                self.sim.ensemble.step(state, context, dt, hooks=self.sim.hooks)
            else:
                self.sim.ensemble.step(state, context, dt)
            self.validate()
            return
        for apply, scale, requests, geometry, callbacks, opaque in self.nodes:
            with ExitStack() as scopes:
                for evaluator, properties in requests.items():
                    scopes.enter_context(evaluator.planned_requests(state, properties))
                apply(state, context, dt * scale)
            if opaque:
                self.validate()
            for callback in callbacks:
                callback(state, context, geometry)
                if not trusted_hook(getattr(callback, '__self__', None)):
                    self.validate()
        for constraint in context.constraints:
            constraint.apply(state, context)
            self.validate()


def custom_conditions(context):
    from ..context import SimulationContext, TargetStress
    from ..schedules import Constant, LinearRamp
    if type(context) is not SimulationContext or 'resolve' in vars(context):
        return True
    target = context.target_stress
    if target is None:
        return False
    if type(target) is not TargetStress or 'resolve' in vars(target):
        return True
    return any(type(s.source) not in (Constant, LinearRamp) for s in target._schedules.values())
