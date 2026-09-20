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
                tuple((k, id(v)) for k, v in sorted(vars(value).items()) if callable(v)))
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


def signature(sim):
    ops = sim.ensemble.op_list
    return (id(sim.ensemble), id(function(sim.ensemble.step)), sim.dt,
            id(function(sim.context.resolve)),
            plan_signature(ops), tuple((id(function(op.apply)),
                tuple((k, configuration(getattr(op, k, None))) for k in
                      ('config', 't_tau', 'tchain', 'tloop', 'pchain', 'ploop')))
                for op, _ in ops),
            tuple(callback_key(h) for h in sim.hooks),
            tuple(callback_key(u) for u in sim.updaters),
            tuple(callback_key(o) for o in sim.observers),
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
    return type(op) in (npt.BoxMomentumOp, npt.MomentumOp, npt.PositionOp, npt.BoxOp,
                       nhc.MTTKNPTBarostatOp, nhc.NoseHooverChainThermostatOp,
                       base.PositionOp, base.MomentumOp) and 'apply' not in vars(op)


class ExecutionPlan:
    def __init__(self, sim):
        self.sim = sim
        self.expected = signature(sim)
        self.generic = function(sim.ensemble.step) is not Ensemble.step
        self.nodes = []
        self.optimized = []
        self.fallbacks = []
        if self.generic:
            self.fallbacks.append('Custom ensemble.step: original execution retained')
            return
        planned = compile_force_plan(sim.ensemble.op_list)
        from ._npt_fusion import compile_fragment
        fused = compile_fragment(sim)
        index = 0
        while index < len(planned):
            op, scale = sim.ensemble.op_list[index]
            changed = getattr(op, 'modifies', None)
            geometry = frozenset({'r', 'box'} if changed is None else {'r', 'box'}.intersection(changed))
            count = 1
            apply = op.apply
            if fused is not None and index == 3:
                apply = fused
                geometry = frozenset({'r'})
                count = 2
                self.optimized.append('NPT momentum half-step + position full-step')
            callbacks = tuple(getattr(h, 'geometry_changed') for h in sim.hooks
                              if geometry and callable(getattr(h, 'geometry_changed', None)))
            self.nodes.append((apply, scale, planned[index].requests, geometry, callbacks,
                               not trusted_operator(op)))
            if not trusted_operator(op):
                self.fallbacks.append(type(op).__name__ + ': opaque Python operator')
            index += count
        self.optimized.insert(0, 'Prepared force requests and operator dispatch')
        if fused is None:
            self.fallbacks.append('NPT fusion unavailable for this sequence/configuration/hooks/storage')

    def validate(self):
        if signature(self.sim) != self.expected:
            raise RuntimeError('Prepared simulation structure/layout changed; call prepare() again')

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
