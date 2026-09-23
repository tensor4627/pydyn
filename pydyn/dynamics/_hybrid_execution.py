"""Native numerical instruction segments with checked Python provider boundaries."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import math
import cupy as cp
from ..constants import Constants
from ..forces.properties import FORCES, MAGNETIC_FORCES, SPIN_TORQUES, VIRIAL
from ..forces.planning import compile_force_plan
from .ensembles import base, nhc, npt, nvt, spin, tspin
from ._resident_execution import CapturedSegment


@dataclass(frozen=True)
class Boundary:
    operator_index: int
    reason: str
    properties: tuple = ()
    target: str = 'state'
    instruction_position: int = 0


def supported(sim):
    """Inspect semantics before allocating or binding any resident storage."""
    from ._atomic_nodes import thermal_methods_supported
    if not thermal_methods_supported(sim):
        return "Custom temperature/DOF semantics retain original execution"
    from .compiler.codegen import supported as layout
    from ..state import State
    if type(sim.state) is not State or not layout(sim.state):
        return 'Layered execution requires built-in contiguous FP64 State'
    if not 1 <= len(sim.ensemble.op_list) <= 128:
        return 'Layered execution supports 1..128 declared operators'
    # This is an MD adapter, never an extension of the pyGAS spin ABI.
    if sim.state.has_extension('spin') and any(type(h).__module__.startswith('pydyn.sampling') for h in sim.hooks):
        return 'Spin sampling remains outside the supported pyGAS domain'
    if hasattr(sim.ensemble.force_evaluator, "bias"):
        return "Sampling configurations rejected by the continuous adapter retain their original path"
    arrays = [sim.state.r, sim.state.p, sim.state.m, sim.state.box]
    for _, extension in sim.state.iter_extensions():
        for name, value in vars(extension).items():
            if isinstance(value, cp.ndarray):
                if value.dtype == cp.bool_ and name == "active_mask":
                    continue
                arrays.append(value)
    if any(type(a) is not cp.ndarray or a.dtype != cp.float64 or not a.flags.c_contiguous
           or a.device.id != cp.cuda.runtime.getDevice() for a in arrays):
        return "Layered execution requires contiguous FP64 numerical state and chains"
    spans = sorted((a.data.ptr,a.data.ptr+a.nbytes) for a in arrays if a.nbytes)
    if any(left[1]>right[0] for left,right in zip(spans,spans[1:])):
        return "Aliased numerical state requires original execution"
    for i, (op, coefficient) in enumerate(sim.ensemble.op_list):
        if type(coefficient) not in (int,float) or not math.isfinite(sim.dt*coefficient):
            return f'Operator {i}: unsupported time coefficient'
        if not callable(getattr(op, 'apply', None)):
            return f'Operator {i}: missing callable apply'
    reasons = [native_reason(sim,op,scale,i) for i,(op,scale) in enumerate(sim.ensemble.op_list)]
    if any(reasons):
        evaluators = [sim.ensemble.force_evaluator, *(getattr(op,'force_evaluator',None)
                      for op,_ in sim.ensemble.op_list)]
        if any(e is not None and not callable(getattr(e,'invalidate',None)) for e in evaluators):
            return 'Opaque operators require provider result invalidation support'
    if all(reasons):
        return 'No native numerical nodes: retain original execution'
    if any(type(op) in (tspin.TSPINKickOp,tspin.TSPINDriftOp,nhc.TSPINNoseHooverChainThermostatOp)
           for op,_ in sim.ensemble.op_list):
        # Re-preparation may follow a valid mask edit. Refresh derived DOF before
        # freezing it; no spin coordinate, momentum or history is evolved.
        sim.state.spin.validate_atom_count(sim.state.N)
    return None


def native_reason(sim, op, coefficient, i):
    """Return a local fallback reason without changing any trajectory data."""
    from ._execution import function
    from .compiler.operators import PointwiseOp
    from .compiler.planner import lower
    from .compiler.registry import registration
    from ..state import SpinExtension, CanonicalSpinExtension
    originals = {**npt._COMPILER_ORIGINALS, **nhc._COMPILER_ORIGINALS,
                 **spin._COMPILER_ORIGINALS, **tspin._COMPILER_ORIGINALS}
    if type(coefficient) not in (int,float) or not math.isfinite(sim.dt*coefficient):
        return f'Operator {i}: unsupported time coefficient'
    cls = type(op)
    if cls in (base.PositionOp, base.MomentumOp, PointwiseOp) or registration(op) is not None:
        # Momentum's unknown provider is deliberately a checked boundary.
        if cls is base.MomentumOp:
            from .compiler.planner import _MOMENTUM_APPLY, _MOMENTUM_FORCES
            if (function(op.apply),function(op._apply_forces),op.modifies,op.required_properties,
                op.required_extensions,op.planning_mode) != (_MOMENTUM_APPLY,_MOMENTUM_FORCES,('p',),(FORCES,),(),'read_then_write'):
                return f'Operator {i}: overridden atomic momentum'
        elif lower(op)[0] is None:
            return f'Operator {i}: overridden pointwise semantics'
        return None
    if cls is nvt.BerendsenTemperatureOp:
        if (function(op.apply),op.modifies,op.required_properties,op.required_extensions,
                op.planning_mode,op._MIN_SCALE,op._MAX_SCALE) != nvt._COMPILER_BERENDSEN:
            return f'Operator {i}: overridden Berendsen semantics'
        return None
    if cls not in originals or (function(op.apply),op.modifies,op.required_properties,
            op.required_extensions,op.planning_mode) != originals[cls]:
        return f'Operator {i}: unknown or overridden numerical implementation'
    if cls is npt.MomentumOp and function(op._apply_forces) is not npt._COMPILER_MOMENTUM_FORCES:
        return f"Operator {i}: overridden NPT force application"
    if cls in nhc._NATIVE_CHAIN_ORIGINALS:
        dimensions = (op.pchain,op.ploop) if cls is nhc.MTTKNPTBarostatOp else (op.tchain,op.tloop)
        if any(type(v) is not int or not 1<=v<=1024 for v in dimensions):
            return f"Operator {i}: unsupported chain dimensions"
        if any(function(getattr(op,k,None)) is not v for k,v in nhc._NATIVE_CHAIN_ORIGINALS[cls].items()):
            return f'Operator {i}: overridden chain recurrence'
    if cls is spin.SIBSpinOp:
        if function(op.calc_omega) is not spin._COMPILER_SIB_OMEGA or spin.sib_transform is not spin._COMPILER_SIB_TRANSFORM:
            return f'Operator {i}: overridden SIB calculation'
        if type(sim.state.get_extension('spin')) is not SpinExtension:
            return f'Operator {i}: SIB requires fixed-spin storage'
    if cls in (tspin.TSPINKickOp,tspin.TSPINDriftOp,nhc.TSPINNoseHooverChainThermostatOp):
        if type(sim.state.get_extension('spin')) is not CanonicalSpinExtension:
            return f'Operator {i}: canonical spin storage required'
    if hasattr(op,'config'):
        from ._npt_fusion import supported as normal
        from .ensembles.barostat import _COMPILER_METHODS
        if (not normal(op.config,sim.state,sim.state.get_extension('mttk_barostat'))
                or any(function(getattr(op.config,k)) is not v for k,v in _COMPILER_METHODS.items())):
            return f'Operator {i}: normal built-in barostat required'
    return None


class HybridExecution:
    def __init__(self, sim, plan, module):
        from . import _spin_nodes as nodes
        from .compiler.codegen import CompiledRegion
        from .compiler.planner import lower
        from .compiler.ir import Expr, PointwiseProgram, Store, field, fma
        from .compiler.operators import PointwiseOp
        from ._device_execution import ResidentThermostatGraph
        self.sim, self.plan, self.module = sim, plan, module
        self.context = sim.conditions
        self.graphs, self.segments, self.code, self.boundaries, self.handlers = [], [], [], [], []
        self.counts = Counter()
        self.parameters = cp.asarray([sim.conditions.particle_dof(sim.state), .026, Constants.mv2_to_e])
        self.reasons = [native_reason(sim, op, scale, i)
                        for i, (op, scale) in enumerate(sim.ensemble.op_list)]
        # Opaque nodes terminate lookahead regardless of their own declarations.
        class Opaque:
            planning_mode = None
        self.planned = compile_force_plan([
            (Opaque() if reason else op, scale)
            for (op, scale), reason in zip(sim.ensemble.op_list, self.reasons)])
        self.force = cp.zeros_like(sim.state.r)
        self.virial = cp.zeros((3,3),dtype=cp.float64)
        self.predictor = None
        self.sib_storage = []
        self.operator_report = []
        self.frozen_masks = []
        self.scalar_snapshots = []
        self.metadata = self.metadata_key()
        state = sim.state
        dummy = state.copy()
        extension = state.get_extension('spin')
        if extension is not None and hasattr(extension,'active_mask'):
            self.frozen_masks.append((extension, extension.active_mask.copy(), extension.degrees_of_freedom))
            self.indices = cp.flatnonzero(extension.active_mask)
        for index, (op, coefficient) in enumerate(sim.ensemble.op_list):
            dt = sim.dt*coefficient
            cls = type(op)
            start = len(self.boundaries)
            instruction_start = len(self.code)
            reason = self.reasons[index]
            from .compiler.registry import registration
            if reason is not None:
                self.boundary(index, 'opaque operator: '+reason,
                              lambda op=op, dt=dt:self.apply_opaque(op,dt),
                              getattr(op,'required_properties',()))
            elif cls in (base.PositionOp,base.MomentumOp,PointwiseOp) or registration(op) is not None:
                program, _ = lower(op)
                if cls is base.MomentumOp:
                    self.request(index,op,FORCES,self.force)
                    if program is None:
                        program = PointwiseProgram((Store('p',fma(Expr('parameter',('kick',)),field('force'),field('p'))),))
                region = CompiledRegion([program])
                segment = self.capture(lambda s,r=region,dt=dt:r.launch(s,[dt],self.force if r.needs_force else None),state,dummy)
                segment.region = region
            elif cls is nhc.NoseHooverChainThermostatOp:
                self.validate_chain(op)
                self.boundary(index,'chain validation',lambda op=op:self.validate_chain(op))
                chain = state.get_extension(op.thermostat_descriptor,required=True)
                times = [c*dt/op.tloop for _ in range(op.tloop) for c in nhc.FOURTH_ORDER_COEFFS]
                segment = ResidentThermostatGraph(module,state,chain,op.tchain,times,parameters=self.parameters)
                self.add_graph(segment)
            elif cls is nvt.BerendsenTemperatureOp:
                from ._atomic_nodes import berendsen
                self.boundary(index,'temperature validation',self.validate_temperature)
                self.capture(lambda s,dt=dt,tau=op.t_tau:berendsen(s,self.parameters,sim.conditions.particle_dof(s),dt,tau),state,dummy)
            elif cls in (tspin.TSPINDriftOp,tspin.TSPINKickOp):
                if cls is tspin.TSPINKickOp:
                    self.request(index,op,MAGNETIC_FORCES,self.force)
                self.capture(lambda s,dt=dt,kick=cls is tspin.TSPINKickOp:nodes.canonical_flow(s.spin,self.indices,dt,self.force if kick else None),state,dummy)
            elif cls is nhc.TSPINNoseHooverChainThermostatOp:
                self.validate_chain(op)
                self.boundary(index,'chain validation',lambda op=op:self.validate_chain(op))
                self.capture(lambda s,op=op,dt=dt:nodes.canonical_chain(s.spin,
                    s.get_extension(op.thermostat_descriptor,required=True),self.indices,op,dt,self.parameters),state,dummy)
            elif cls is spin.SIBSpinOp:
                self.sib(index,op,dt,state,dummy)
            elif cls is nhc.MTTKNPTBarostatOp:
                self.validate_pressure(op)
                self.boundary(index,'temperature validation',self.validate_temperature)
                self.capture(lambda s,op=op,dt=dt:nodes.pressure_chain(s.mttk_barostat,op,dt,self.parameters),state,dummy)
            elif cls in (npt.PositionOp,npt.MomentumOp,npt.BoxOp):
                from .ensembles._linear_kernels import direct_evolve
                if cls is npt.MomentumOp:
                    self.request(index,op,FORCES,self.force)
                name = {npt.PositionOp:'r',npt.MomentumOp:'p',npt.BoxOp:'box'}[cls]
                mode = {npt.PositionOp:'position',npt.MomentumOp:'momentum',npt.BoxOp:'box'}[cls]
                def affine(s,op=op,dt=dt,name=name,mode=mode):
                    result = direct_evolve(op.config,s.mttk_barostat,getattr(s,name),dt,s.box,n=s.N,mode=mode,
                        source=s.p if mode=='position' else self.force if mode=='momentum' else None,
                        masses=s.m if mode=='position' else None,force_scale=Constants.e_to_mv2 if mode=='momentum' else 1.)
                    if result is None: raise RuntimeError('Unsupported native affine storage')
                    cp.copyto(getattr(s,name),result)
                    return result
                self.capture(affine,state,dummy)
            elif cls is npt.BoxMomentumOp:
                self.request(index,op,VIRIAL,self.virial)
                from ._pressure_segment import capture_drive
                segment = capture_drive(sim,module,op,dt,state,dummy,self.virial)
                self.add_graph(segment)
            changed = getattr(op, 'modifies', None)
            geometry = frozenset({'r','box'} if changed is None else {'r','box'}.intersection(changed))
            if geometry and sim.hooks:
                def notify(geometry=geometry):
                    for hook in sim.hooks:
                        callback = getattr(hook,'geometry_changed',None)
                        if callback is not None:
                            callback(state,self.context,geometry)
                            self.plan.validate()
                self.boundary(index,'geometry notification',notify)
            self.operator_report.append(dict(operator_indices=[index],operators=[cls.__name__],
                kind='python_operator' if reason else 'native_numerical_nodes',
                reason=reason, instruction_range=[instruction_start,len(self.code)],
                graph_submissions=sum(c>=0 for c in self.code[instruction_start:]),
                python_boundaries=[vars(b) for b in self.boundaries[start:]],
                provider_route=self.provider_route(op)))
        for constraint in sim.context.constraints:
            self.boundary(len(sim.ensemble.op_list),'constraint',lambda c=constraint:c.apply(state,self.context))
        self.program = module.ResumableProgram(self.graphs,self.code)
        self.buffer_bytes = sum(a.nbytes for a in (self.force,self.virial,self.parameters,*self.sib_storage))+sum(
            getattr(s,'buffer_bytes',s.pool.total_bytes()) for s in self.segments)

    def apply_opaque(self, op, dt):
        # Unknown mutations include provider parameters, not only State fields.
        # Invalidate all routes before/after and never infer validity from dt.
        evaluators = {id(e):e for e in [self.sim.ensemble.force_evaluator,
            *(getattr(node,'force_evaluator',None) for node,_ in self.sim.ensemble.op_list)]
            if e is not None}
        def invalidate():
            for evaluator in evaluators.values():
                callback = getattr(evaluator,'invalidate',None)
                if callable(callback):
                    callback()
        invalidate()
        try:
            op.apply(self.sim.state,self.context,dt)
        finally:
            invalidate()

    @staticmethod
    def provider_route(op):
        evaluator = getattr(op,'force_evaluator',None)
        if evaluator is None:
            return None
        registry = getattr(evaluator,'registry',None)
        if registry is None:
            return {'interface':type(evaluator).__module__+'.'+type(evaluator).__name__}
        providers = getattr(registry,'_providers',{})
        default = getattr(registry,'default_model',None)
        return {prop:type(providers.get(prop,default)).__module__+'.'+type(providers.get(prop,default)).__name__
                for prop in op.required_properties}

    def __del__(self):
        for graph in getattr(self,'graphs',()):
            try:
                graph.synchronize()
            except Exception:
                pass

    def add_graph(self, segment):
        self.code.append(len(self.graphs));self.graphs.append(segment.graph);self.segments.append(segment)

    def capture(self, function, state, dummy):
        segment = CapturedSegment(self.module,lambda:function(dummy),lambda:function(state))
        self.add_graph(segment)
        return segment

    def boundary(self, index, reason, callback, properties=(), target='state'):
        self.code.append(-len(self.boundaries)-1)
        self.boundaries.append(Boundary(index,reason,tuple(properties),target,len(self.code)-1))
        self.handlers.append(callback)

    def request(self,index,op,prop,output,target='state'):
        def compute():
            state = self.sim.state if target=='state' else self.predictor
            with ExitStack() as scopes:
                for evaluator, requests in self.planned[index].requests.items():
                    scopes.enter_context(evaluator.planned_requests(state,requests))
                results = op.force_evaluator.compute(state,self.context,properties=[prop])
            # Unknown providers retain their original checked interface. A
            # returned callback may replace state arrays at this boundary.
            cp.copyto(output,results[prop])
        self.boundary(index,'checked provider',compute,(prop,),target)

    def sib(self,index,op,dt,state,dummy):
        from . import _spin_nodes as nodes
        noise = cp.empty_like(state.r)
        drift, factor = cp.empty(state.N),cp.empty(state.N)
        predicted = cp.empty_like(state.r)
        self.sib_storage.extend((noise,drift,factor,predicted))
        self.scalar_snapshots.append((op,op.noise_base.copy()))
        self.capture(lambda s:nodes.sib_factors(s.spin,op,dt,self.parameters,drift,factor),state,dummy)
        self.boundary(index,'CuPy random draw',lambda:cp.copyto(noise,cp.random.randn(state.N,3)))
        self.request(index,op,SPIN_TORQUES,self.force)
        self.capture(lambda s:nodes.sib_update(s.spin.vector,s.spin.vector,self.force,noise,drift,factor,
            op.alpha_t,predicted,True),state,dummy)
        def predictor():
            self.predictor = state.copy()
            self.predictor.spin.vector = predicted.copy()
        self.boundary(index,'independent predictor State.copy',predictor,target='predictor')
        self.request(index,op,SPIN_TORQUES,self.force,target='predictor')
        self.capture(lambda s:nodes.sib_update(s.spin.vector,predicted,self.force,noise,drift,factor,
            op.alpha_t,s.spin.vector,False),state,dummy)
        self.boundary(index,'release predictor',lambda:setattr(self,'predictor',None),target='predictor')

    def validate_temperature(self):
        from .._validation import _validate_positive_real
        _validate_positive_real(self.context.target_temp,'target_temp')

    def validate_chain(self,op):
        state, context = self.sim.state,self.context
        op._validate_target_temperature(context);op._validate_runtime_domain(state)
        chain = state.get_extension(op.thermostat_descriptor,required=True)
        expected = op._make_extension(Q=None,eta=None,p_eta=None,context=context,dof=op._degrees_of_freedom(state,context))
        if type(chain) is not type(expected) or not chain.configure_same_as(expected):
            raise ValueError('Existing thermostat extension does not match operator configuration')
        op._validate_chain_structure(chain)

    def validate_pressure(self,op):
        if any(type(v) is not int or not 1<=v<=1024 for v in (op.pchain,op.ploop)):
            raise ValueError('Unsupported pressure chain dimensions')
        chain = self.sim.state.mttk_barostat
        if any(getattr(chain,k).shape!=(op.pchain+1,) for k in ('xi','p_xi','R')):
            raise ValueError('Pressure chain layout mismatch')

    def metadata_key(self):
        return tuple((name,tuple((k,repr(v)) for k,v in sorted(vars(ext).items())
            if not isinstance(v,cp.ndarray))) for name,ext in self.sim.state.iter_extensions())

    def validate(self):
        from ._atomic_nodes import thermal_methods_supported
        if not thermal_methods_supported(self.sim):
            raise RuntimeError("Temperature/DOF semantics changed; call prepare() again")
        if self.metadata_key()!=self.metadata:
            raise RuntimeError("Extension configuration changed; call prepare() again")
        for extension, mask, dof in self.frozen_masks:
            if not bool(cp.array_equal(extension.active_mask,mask)) or extension.degrees_of_freedom!=dof:
                raise RuntimeError('Active spin mask/DOF changed; call prepare() again')
            extension.validate_atom_count(self.sim.state.N)
        for op, noise_base in self.scalar_snapshots:
            if not bool(cp.array_equal(op.noise_base,noise_base)):
                raise RuntimeError('SIB coefficients changed; call prepare() again')

    def execute(self,state,context,dt):
        from ._device_execution import _PARAMETERS
        import numpy as np
        self.context = context
        self.validate()
        if context.target_temp is None and any(type(op) is spin.SIBSpinOp for op,_ in self.sim.ensemble.op_list):
            raise TypeError("SIB requires a numeric target_temp")
        _PARAMETERS((1,),(1,),(self.parameters,np.float64(context.particle_dof(state)),
            np.float64(Constants.kB*(context.target_temp if context.target_temp is not None else 1.)),np.float64(Constants.mv2_to_e)))
        for segment in self.segments:
            if hasattr(segment, "stress"):
                segment.stress[:] = cp.asarray([context.target_stress.get(k,0.) for k in ("x","y","z","xy","xz","yz")])
        self.program.begin()
        try:
            while True:
                boundary = self.program.resume(cp.cuda.get_current_stream().ptr)
                if boundary < 0: break
                self.handlers[boundary]()
                self.counts[self.boundaries[boundary].reason] += 1
                self.plan.validate()
                if self.boundaries[boundary].reason.startswith('opaque operator:'):
                    # Opaque callbacks may update live thermodynamic inputs.
                    _PARAMETERS((1,),(1,),(self.parameters,np.float64(context.particle_dof(state)),
                        np.float64(Constants.kB*(context.target_temp if context.target_temp is not None else 1.)),
                        np.float64(Constants.mv2_to_e)))
                    for segment in self.segments:
                        if hasattr(segment,'stress'):
                            segment.stress[:] = cp.asarray([context.target_stress.get(k,0.)
                                for k in ('x','y','z','xy','xz','yz')])
                self.program.acknowledge()
        except BaseException as error:
            self.program.fail()
            self.sim._hook_error(error)
            self.sim._failed = True
            raise


def prepare(plan,sim):
    reason = supported(sim)
    if reason:
        plan.fallbacks.append(reason)
        return False
    from ._native_execution import load_native
    module = load_native()
    if module is None:
        plan.fallbacks.append('Optional native numerical extension unavailable')
        return False
    if getattr(module,'instruction_cursor_abi',None)!=1:
        raise RuntimeError('Instruction cursor ABI mismatch; rebuild native extensions')
    from ._resident_state import ResidentState
    plan.resident_state = ResidentState(sim.state)
    try:
        executor = HybridExecution(sim,plan,module)
    except BaseException:
        plan.resident_state.close()
        raise
    plan.hybrid_execution = executor
    plan.execute = executor.execute
    plan.backend, plan.execution_type = 'device','hybrid'
    plan.native_executor = None
    plan.chain_executors = ()
    plan.device_executors = []
    plan.buffer_bytes = plan.resident_state.buffer_bytes+executor.buffer_bytes
    plan.operator_compilation = executor.operator_report
    plan.captured = [f"{r['operators'][0]}: native numerical graph" for r in executor.operator_report
                     if r["kind"] == "native_numerical_nodes"]
    plan.optimized = ['Resumable native instruction program',*plan.captured]
    plan.fallbacks = sorted({b.reason for b in executor.boundaries})
    return True
