"""Preparation and public boundaries for the optional native resident loop."""
import ctypes as ct
from types import SimpleNamespace
import cupy as cp
from ._capture_guard import capture_guard
import numpy as np
from ..constants import Constants
from ._evaluator_routes import resident_evaluator


class CapturedSegment:
    def __init__(self, module, warm, capture):
        self.graph = module.DeviceGraph()
        self.pool = cp.cuda.MemoryPool()
        stream = cp.cuda.ExternalStream(self.graph.stream_ptr)
        ready = cp.cuda.get_current_stream().record()
        with stream, cp.cuda.using_allocator(self.pool.malloc):
            stream.wait_event(ready)
            warm()
            stream.synchronize()
            with capture_guard(self.graph):
                self.keep = capture()

    def __del__(self):
        graph = getattr(self, 'graph', None)
        if graph is not None:
            try:
                graph.synchronize()
            except Exception:
                pass


def observer_interval(observer):
    from ..observers import scheduled_interval
    return scheduled_interval(observer)


def runtime_methods(sim):
    from ._execution import function
    from ..schedules import as_schedule
    sources=[as_schedule(sim.context.target_temp if sim.context.target_temp is not None else 1.)]
    target = sim.context.target_stress
    sources.extend(v.source for v in stress_schedules(sim).values())
    return (function(sim.context.resolve),function(target.resolve) if target is not None else None,
            tuple(function(s.value_at) for s in sources),
            tuple((function(c.apply),c.removed_dof) for c in sim.context.constraints))


def stress_schedules(sim):
    target = sim.context.target_stress
    return {} if target is None else target._schedules


_DEFAULT_REBUILD_SCHEDULE = (0, 1, True, True)


def neighbor_rebuild_schedule(service):
    # A checked query can lazily allocate the Python master while a resident
    # plan is active. Allocation alone does not change its rebuild policy.
    master = service._master
    if master is None:
        return _DEFAULT_REBUILD_SCHEDULE
    return master.delay, master.every, master.check, master.safety_check


def native_support(sim, instructions=None):
    evaluator, reason = resident_evaluator(sim.ensemble)
    if reason:
        return reason
    from ._atomic_nodes import thermal_methods_supported
    if not thermal_methods_supported(sim):
        return "Custom temperature/DOF semantics retain Python execution"
    from ._execution import function, trusted_evaluator
    from ._execution_adapters import (
        public_registry_supported, resident_binding, resident_hooks_are_trusted,
    )
    from ..state import State
    from ..context import SimulationContext, TargetStress, _RESIDENT_RESOLVERS
    if type(sim.state) is not State or type(sim.context) is not SimulationContext or 'resolve' in vars(sim.context):
        return 'Custom state/context execution retains Python boundaries'
    target = sim.context.target_stress
    if (function(sim.context.resolve) is not _RESIDENT_RESOLVERS[0]
            or (target is not None and (type(target) is not TargetStress
                or function(target.resolve) is not _RESIDENT_RESOLVERS[1]))):
        return 'Overridden context/stress resolution retains Python execution'
    # Plain providers must not import the optional sampling/Torch stack merely
    # to discover that the native NEP adapter does not apply.
    from ..forces.nep_force import NEPForceModel
    if not trusted_evaluator(evaluator, resident=True):
        return 'Unknown force evaluator retains checked Python execution'
    binding, public = resident_binding(evaluator)
    if binding is None:
        return 'Unknown force evaluator retains checked Python execution'
    base = binding.base
    from ._hotpp_resident import is_hotpp, unsupported
    hotpp = is_hotpp(base.registry.default_model) if public_registry_supported(base) else False
    if public is not None and (not public_registry_supported(base) or not trusted_evaluator(base, resident=hotpp)):
        return 'Public resident binding requires an ordinary physical evaluator'
    if not hotpp and type(base.registry.default_model) is not NEPForceModel:
        return 'Native loop requires one NEP provider; use checked Python boundaries'
    reason = binding.unsupported(sim)
    if reason:
        return reason
    pbc = None if sim.state.pbc is None else cp.asarray(sim.state.pbc)
    if pbc is None or pbc.shape != (3,) or not bool(cp.all(pbc)):
        if hotpp:
            return "Native HotPP neighbor loop requires full three-dimensional PBC"
        return 'Native NEP neighbor loop requires full three-dimensional PBC'
    from ..neighbors.shared import NeighborView, SharedNeighborList
    from cupyx import geterr
    from .ensembles import _work_kernels
    from .compiler.npt import pressure_config
    config=pressure_config(sim)
    if config is not None and (cp.__version__ != '13.6.0' or geterr()['linalg'] != 'ignore' or not _work_kernels._KNOWN_LU):
        return 'Native captured BLAS requires the verified CuPy 13.6 FP64/LU configuration'
    if any(hasattr(op,'config') and op.config is not config for op,_ in sim.ensemble.op_list):
        return 'Different NPT component configurations retain Python execution'
    if instructions is None:
        return 'Resident execution requires a compiled operator program'
    from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY
    if (len(sim.hooks) != len(binding.hooks)
            or any(hook is not bound for hook, bound in zip(sim.hooks, binding.hooks))
            or not resident_hooks_are_trusted(evaluator, sim.hooks) or sim.updaters
            or any(type(c) is not RemoveCOMMomentum or function(c.apply) is not _RESIDENT_COM_APPLY for c in sim.context.constraints)):
        return 'Custom hooks/updaters/constraints retain Python execution'
    from ..schedules import Constant, LinearRamp, as_schedule, _RESIDENT_SCHEDULE_VALUES
    if type(as_schedule(sim.context.target_temp if sim.context.target_temp is not None else 1.)) not in (Constant, LinearRamp):
        return 'Custom temperature schedule retains Python execution'
    if any(type(v.source) not in (Constant, LinearRamp) for v in stress_schedules(sim).values()):
        return 'Custom pressure schedule retains Python execution'
    sources=[as_schedule(sim.context.target_temp if sim.context.target_temp is not None else 1.)]
    sources.extend(v.source for v in stress_schedules(sim).values())
    if any(function(s.value_at) is not _RESIDENT_SCHEDULE_VALUES[type(s)] for s in sources):
        return 'Overridden schedules retain Python execution'
    physical = base.registry.default_model
    if hotpp:
        reason = unsupported(physical, sim)
        if reason:
            return reason
    else:
        if type(physical) is not NEPForceModel or any(v is not physical for v in base.registry._providers.values()):
            return 'Native loop requires one NEP provider'
        from ..forces.nep_force import _RESIDENT_ORIGINALS as nep_methods
        if any(function(getattr(physical,k,None)) is not v for k,v in nep_methods.items()):
            return 'Overridden NEP methods retain Python execution'
        abi=getattr(physical._lib,'pydyn_nep_candidates_abi_version',None)
        if abi is None:
            return 'NEP library has no versioned candidate ABI; rebuild the optional bridge'
        abi.argtypes=[];abi.restype=ct.c_int
        if abi()!=1:
            raise RuntimeError('Incompatible NEP candidate ABI version')
        if physical._candidates is None or physical.neighbor_backend != 'pydyn':
            return 'Native loop requires NEP candidate CSR support'
    if type(physical.neighbor_list) is not NeighborView:
        return 'Native loop requires shared checked neighbor views'
    service = physical.neighbor_list.service
    if type(service) is not SharedNeighborList or not binding.check_neighbor_service(service):
        return 'Native loop requires one shared neighbor service'
    if neighbor_rebuild_schedule(service) != _DEFAULT_REBUILD_SCHEDULE:
        return 'Custom neighbor rebuild schedules retain Python execution'
    return None


class ResidentExecution:
    def __init__(self, sim, plan, module):
        evaluator, reason = resident_evaluator(sim.ensemble)
        if reason:
            raise RuntimeError(reason)
        import torch
        from . import _native_npt
        from ._native_neighbor_kernels import kernel_packet
        from .ensembles import nhc, _drive_kernels
        from .ensembles.barostat_work import external_work_gradient_tensor
        from ase.data import atomic_numbers
        self.sim, self.plan = sim, plan
        instructions = getattr(plan, "native_operator_program", None)
        from .compiler.npt import BAROSTAT, THERMOSTAT, DRIVE, POINTWISE, ATOMIC_POSITION, ATOMIC_MOMENTUM, BERENDSEN
        from ._execution_adapters import resident_binding
        self.evaluator = evaluator
        self.binding, self.public_adapter = resident_binding(evaluator)
        self.physical = self.binding.base.registry.default_model
        service = self.physical.neighbor_list.service
        self.service = service
        state = sim.state
        self.barostat = barostat = state.get_extension('mttk_barostat')
        from .compiler.npt import pressure_config
        config = pressure_config(sim)
        self.tensors = {}
        def tensor(a):
            return torch.from_dlpack(a)
        arrays = dict(r=state.r, p=state.p, m=state.m, h=state.box,
                      **({n:getattr(barostat,n) for n in ('xi','p_xi','R','box_p','W')} if barostat is not None else {}))
        self.buffers = dict(force=cp.empty_like(state.r), virial=cp.empty((3,3)),
                            physical_virial=cp.empty((3,3)), energy=cp.empty(()),stress=cp.zeros(6))
        arrays.update(self.buffers)
        thermal = plan.device_executors
        if instructions is None:
            arrays.update(thermal0=thermal[0].parameters,thermal1=thermal[1].parameters)
        else:
            shared_parameters = thermal[0].parameters if thermal else cp.asarray([3.*state.N,.026,1.])
            arrays.update(thermal0=shared_parameters,thermal1=shared_parameters)
        from ._hotpp_resident import HotPPGraph, is_hotpp
        self.hotpp = None
        if is_hotpp(self.physical):
            if getattr(module, "hotpp_replay_abi", None) != 1:
                raise RuntimeError("Rebuild _native_device with HotPP replay ABI 1")
            self.hotpp = HotPPGraph(self.physical, state.copy())
            if self.hotpp.geometry64 and getattr(module, "hotpp_geometry64_abi", None) != 1:
                raise RuntimeError("Rebuild _native_device for HotPP FP64 geometry")
            self.buffers["physical_force"] = self.force = cp.empty_like(state.r)
        else:
            self.engine = self.physical._new_engine(state.N, state.r.device.id)
            elements = np.asarray([atomic_numbers[s] for s in self.physical.symbols])
            numbers = cp.asnumpy(state.atomic_number)
            if not np.isin(numbers,elements).all():
                raise ValueError('State contains species absent from NEP')
            order = np.argsort(elements)
            types = np.ascontiguousarray(order[np.searchsorted(elements[order],numbers)],dtype=np.int32)
            self.physical._check(self.physical._lib.pydyn_nep_configure_types(self.engine.ptr,types.ctypes.data))
            self.energy = self.engine.array(0,(state.N,))
            self.force = self.engine.array(1,(3,state.N)).T
            self.virial = self.engine.array(2,(9,state.N))
        arrays['physical_force'] = self.force
        if instructions is None:
            op,scale = sim.ensemble.op_list[0]
            arrays['barostat_times'] = cp.asarray([c*(sim.dt*scale)/op.ploop for _ in range(op.ploop) for c in nhc.FOURTH_ORDER_COEFFS])
        else:
            # Each pressure-chain node owns its original time coefficients.
            for node in instructions:
                if node.kind == BAROSTAT:
                    op = sim.ensemble.op_list[node.indices[0]][0]
                    arrays['barostat_times_'+str(node.indices[0])] = cp.asarray(
                        [c*node.dt/op.ploop for _ in range(op.ploop) for c in nhc.FOURTH_ORDER_COEFFS])
            arrays['barostat_times'] = cp.empty(0,dtype=cp.float64)
        self.arrays = arrays
        self.tensors = {k:tensor(a) for k,a in arrays.items()}
        kernels,self.kernel_owners = kernel_packet()
        if self.hotpp is not None:
            from ._hotpp_resident import add_kernels, select_bridge, select_cell_cache, select_displacement
            self.tensors.update(self.hotpp.tensors)
            self.hotpp.bridge, self.hotpp.bridge_reason = select_bridge(
                module, self.physical, self.binding.cv_size)
            self.hotpp.cell_cache, self.hotpp.cell_cache_reason = select_cell_cache(
                module, self.physical, self.hotpp.bridge)
            self.hotpp.cell_cache_abi = getattr(module, "hotpp_cell_cache_abi", None)
            self.hotpp.displacement, self.hotpp.displacement_reason = select_displacement(
                module, self.physical, self.hotpp.cell_cache)
            self.hotpp.displacement_abi = getattr(module, "hotpp_displacement_abi", None)
            add_kernels(self.kernel_owners, self.hotpp.bridge, self.hotpp.cell_cache,
                        self.hotpp.displacement, geometry64=self.hotpp.geometry64)
            kernels.update({k: v.kernel.ptr for k, v in self.kernel_owners.items() if k.startswith("hotpp_")})
        self.neighbors = module.NativeNeighbors(self.tensors['r'],self.tensors['h'],service.cutoff,service.skin,
            *self.binding.neighbor_parameters(service),kernels)
        self.neighbors.set_policy({'lammps':0,'deformation':1,'rebuild':2}[service.cell_policy])
        # Warm unrelated state; graph capture queues operations without replaying
        # them on the live trajectory. Keep graph allocations in private pools.
        dummy = state.copy()
        dummy_barostat = dummy.get_extension('mttk_barostat')
        zero_virial = cp.zeros((3,3))
        if config is not None:
            self.blas = _native_npt.CaptureBlas()
            # Reuse fixed BLAS/LU scratch so pointer-array setup is outside capture.
            self.blas_scratch = (cp.empty((3,3)),cp.empty(3,dtype=cp.int32),cp.empty((),dtype=cp.int32))
            lu,piv,info=self.blas_scratch
            self.lu_addresses=cp.asarray([lu.data.ptr],dtype=cp.uintp)
            from .ensembles.barostat import CELL_COMPONENTS,COUPLING_COMPONENTS
            dynamic_source = _drive_kernels.dynamic_source()
            self.dynamic_drive=cp.RawKernel(dynamic_source,'box_drive',options=('--fmad=false',))
            active=sum(1<<CELL_COMPONENTS.index(c) for c in config.components)
            coupled=sum(1<<CELL_COMPONENTS.index(c) for c in COUPLING_COMPONENTS[config.couple])
        def drive(s,b,v,dt):
            from .ensembles._work_kernels import _gradient
            velocity=s.p/s.m[:,None]
            raw=cp.empty((3,3))
            stream=cp.cuda.get_current_stream().ptr
            self.blas.kinetic(s.p.data.ptr,velocity.data.ptr,raw.data.ptr,s.N,stream)
            kinetic=raw*Constants.mv2_to_e
            cp.copyto(lu,s.box)
            self.blas.lu(self.lu_addresses.data.ptr,piv.data.ptr,info.data.ptr,stream)
            work=b.static_external_work()
            if sim.conditions.target_stress_is_static and work is not None:
                gradient=cp.empty((3,3))
                _gradient((1,),(1,),(s.box,work.deviatoric_sigma,lu,piv,info,np.float64(work.hydrostatic_pressure),gradient))
                if not _drive_kernels.update(config,v,kinetic,b.box_p,s.N,dt,gradient=gradient,physical=True):
                    raise RuntimeError('Unsupported resident box drive')
            else:
                # Original determinant sign/log/exp order on the same pivoted LU.
                diag=cp.diag(lu)
                changes=cp.count_nonzero(piv != cp.arange(1,4))+cp.count_nonzero(diag < 0)
                signs=((changes % 2)*-2+1).astype(cp.float64)
                logdet=cp.log(cp.abs(diag)).sum()
                volume=cp.abs(cp.where(info>0,0.,signs)*cp.exp(cp.where(info>0,-cp.inf,logdet)))
                self.dynamic_drive((1,),(1,),(v,kinetic,v,volume,b.box_p,np.int32(active),np.int32(coupled),
                    np.int64(s.N),np.float64(dt),np.int32(1),np.int32(1),self.buffers['stress']))
                gradient=volume
            return velocity,raw,kinetic,gradient
        drive_times = [sim.dt*.5]*2 if instructions is None else [node.dt for node in instructions if node.kind == DRIVE]
        self.drive_segments = [CapturedSegment(_native_npt,lambda dt=dt:drive(dummy,dummy_barostat,zero_virial,dt),
              lambda dt=dt:drive(state,barostat,self.buffers['virial'],dt)) for dt in drive_times]
        virial_order = cp.asarray([0,3,4,6,1,5,7,8,2])
        def reduce(e,v):
            energy=e.sum();virial=v.sum(axis=1)[virial_order].reshape(3,3)
            cp.copyto(self.buffers['energy'],energy)
            cp.copyto(self.buffers['physical_virial'],virial)
            return energy,virial,virial_order
        self.reduction = None if self.hotpp is not None else CapturedSegment(_native_npt,lambda:reduce(cp.zeros_like(self.energy),cp.zeros_like(self.virial)),
                                        lambda:reduce(self.energy,self.virial))
        thermal = plan.device_executors
        for segment in thermal:
            segment.parameters[:] = cp.asarray([sim.conditions.particle_dof(state),Constants.kB*sim.conditions.target_temp,Constants.mv2_to_e])
        graphlist = [t.graph for t in thermal]+[t.graph for t in self.drive_segments]
        reduction_slot = -1
        if self.reduction is not None:
            reduction_slot = len(graphlist)
            graphlist.append(self.reduction.graph)
        self.pointwise_segments = {}
        pointwise_slots = {}
        if instructions is not None:
            from .compiler.codegen import CompiledRegion
            for node in instructions:
                if node.kind not in (POINTWISE, ATOMIC_POSITION, ATOMIC_MOMENTUM):
                    continue
                index = node.indices[0]
                from .compiler.planner import lower
                program, reason = lower(sim.ensemble.op_list[index][0], resident=True)
                if program is None:
                    raise RuntimeError(reason)
                region = CompiledRegion([program])
                # Compile and execute warmup only on independent state. Capture
                # binds resident addresses without advancing the live trajectory.
                segment = CapturedSegment(_native_npt,
                    lambda r=region, dt=node.dt: r.launch(dummy, [dt], cp.zeros_like(dummy.r) if r.needs_force else None),
                    lambda r=region, dt=node.dt: r.launch(state, [dt], self.buffers['force'] if r.needs_force else None))
                segment.region = region  # Own the generated kernel through every replay.
                self.pointwise_segments[index] = segment
                pointwise_slots[index] = len(graphlist)
                graphlist.append(segment.graph)
        self.berendsen_segments = {}
        if instructions is not None:
            from ._atomic_nodes import berendsen
            for node in instructions:
                if node.kind != BERENDSEN:
                    continue
                index = node.indices[0]
                op = sim.ensemble.op_list[index][0]
                params = arrays['thermal0']
                dof = sim.conditions.particle_dof(state)
                segment = CapturedSegment(_native_npt,
                    lambda dt=node.dt, tau=op.t_tau: berendsen(dummy, params, dof, dt, tau),
                    lambda dt=node.dt, tau=op.t_tau: berendsen(state, params, dof, dt, tau))
                self.berendsen_segments[index] = segment
                pointwise_slots[index] = len(graphlist)
                graphlist.append(segment.graph)
        self.constraint_segment=None
        if sim.context.constraints:
            def constrain(s):
                for constraint in sim.context.constraints:
                    constraint.apply(s,sim.conditions)
            self.constraint_segment=CapturedSegment(_native_npt,lambda:constrain(dummy),lambda:constrain(state))
            graphlist.append(self.constraint_segment.graph)
        bridge = [] if self.hotpp is not None else [ct.cast(self.physical._candidates,ct.c_void_p).value,
                  ct.cast(self.physical._lib.pydyn_nep_error,ct.c_void_p).value,self.engine.ptr]
        axes = [config.components.index(a) if config is not None and a in config.components else -1 for a in ('x','y','z')]
        self.sampling_implementation = self.binding.implementation
        if self.hotpp is not None and not self.binding.cv_size:
            self.sampling_implementation = self.hotpp.label
        self.program = module.ResidentProgram(self.tensors,self.binding.history or {},graphlist,self.neighbors,
            self.binding.artifact,bridge,axes,sim.dt,Constants.e_to_mv2,Constants.kB*(sim.conditions.target_temp if sim.conditions.target_temp is not None else 1.),
            sim.conditions.particle_dof(state),Constants.mv2_to_e,
            barostat.pressure_dof if barostat is not None else 0.,len(barostat.R)-1 if barostat is not None else 0,
            self.binding.cv_size)
        if self.hotpp is not None:
            self.program.configure_hotpp(self.hotpp.replay, self.physical.cutoff**2)
            if self.hotpp.bridge:
                # configure_hotpp keeps the private owner through the last event.
                self.hotpp.replay.kernel_owners = self.kernel_owners
                self.program.enable_hotpp_native_bridge()
                if self.hotpp.cell_cache:
                    self.program.enable_hotpp_cell_cache()
                    if self.hotpp.displacement:
                        self.program.enable_hotpp_displacement()
        if instructions is not None:
            thermal_slots = {g.operator_index:i for i,g in enumerate(thermal)}
            drive_slots = iter(range(len(thermal),len(thermal)+len(self.drive_segments)))
            code, chain_times = [], []
            for node in instructions:
                slot = -1
                if node.kind == THERMOSTAT:
                    slot = thermal_slots[node.indices[0]]
                elif node.kind in (POINTWISE, ATOMIC_POSITION, ATOMIC_MOMENTUM, BERENDSEN):
                    slot = pointwise_slots[node.indices[0]]
                elif node.kind == DRIVE:
                    slot = next(drive_slots)
                elif node.kind == BAROSTAT:
                    slot = len(chain_times)
                    chain_times.append(self.tensors['barostat_times_'+str(node.indices[0])])
                code.append([node.kind,slot,node.dt])
            self.program.configure_plan(code,chain_times,reduction_slot,
                                        -1 if self.constraint_segment is None else len(graphlist)-1)
        self.program.set_schedules(self.schedules())
        self.model_signature = self._model_signature()
        self.frozen = self.key()
        self.last_calls = 0
        self.buffer_bytes = sum(a.nbytes for a in self.buffers.values())+sum(x.pool.total_bytes() for x in self.drive_segments+[self.reduction]+list(self.pointwise_segments.values())+list(self.berendsen_segments.values()) if x is not None)
        cp.cuda.get_current_stream().synchronize()

    def schedules(self):
        from ..schedules import as_schedule,Constant
        def encode(source,factor):
            s=as_schedule(source)
            return ([s.value,s.value,0.,0.,factor] if type(s) is Constant
                    else [s.start,s.stop,s.start_time,s.end_time,factor])
        stress=stress_schedules(self.sim)
        return [encode(self.sim.context.target_temp if self.sim.context.target_temp is not None else 1.,Constants.kB)]+[
            encode(stress[k].source,stress[k].factor) if k in stress else [0.,0.,0.,0.,1.]
            for k in ('x','y','z','xy','xz','yz')]

    def key(self):
        # Freeze captured scalar/configuration inputs, not evolving state arrays.
        p=self.physical; s=self.service
        from ..forces.nep_force import _RESIDENT_ORIGINALS as nep_methods
        from ._execution import function
        from ._hotpp_resident import is_hotpp, signature
        if is_hotpp(p):
            physical_key = signature(p)
        else:
            physical_key = (tuple(id(function(getattr(p,k,None))) for k in nep_methods), id(p._candidates))
        return (runtime_methods(self.sim),self.sim.context.target_temp,repr(stress_schedules(self.sim)),
                physical_key,
                self.binding.key(),
                neighbor_rebuild_schedule(s),
                p.cache_parameter_key(), s.cutoff,s.skin,s.cell_policy,
                self.barostat.reference_hydrostatic_pressure if self.barostat is not None else None,
                tuple((name,tuple((k,repr(v)) for k,v in sorted(vars(ext).items())
                                 if not isinstance(v,cp.ndarray))) for name,ext in self.sim.state.iter_extensions()),
                tuple((id(o),getattr(o,'interval',None)) for o in self.sim.observers))

    def _model_signature(self):
        return self.binding.model_signature()

    def validate(self):
        from ._atomic_nodes import thermal_methods_supported
        if not thermal_methods_supported(self.sim):
            raise RuntimeError("Temperature/DOF semantics changed; call prepare() again")
        if cp.cuda.runtime.getDevice()!=self.sim.state.r.device.id:
            raise RuntimeError("Current CUDA device differs from resident state")
        if self.hotpp is not None:
            from ._hotpp_resident import unsupported
            if unsupported(self.physical, self.sim):
                raise RuntimeError("HotPP resident configuration changed; call prepare() again")
            self.hotpp.validate()
        if self.public_adapter is not None:
            from ._execution import trusted_evaluator
            from ._execution_adapters import public_registry_supported, public_resident_provider
            public = public_resident_provider(self.evaluator)
            if (public is None or public[1] is not self.public_adapter
                    or not public_registry_supported(self.binding.base)
                    or not trusted_evaluator(self.binding.base, resident=self.hotpp is not None)
                    or not self.public_adapter.trusts_hooks(self.sim.hooks)):
                raise RuntimeError('Resident provider or hook configuration changed; call prepare() again')
        if self._model_signature() != self.model_signature:
            raise RuntimeError('Native sampling model/configuration changed; call prepare() again')
        if self.key()!=self.frozen:
            raise RuntimeError('Native configuration changed; call prepare() again')
        self.binding.validate(self)

    def run(self,nsteps):
        from operator import index
        from ..observers import due_observers, notify_observer
        nsteps = index(nsteps)
        if nsteps <= 0:
            return
        stop = self.sim.step_count + nsteps
        while self.sim.step_count < stop:
            remaining = stop-self.sim.step_count
            for observer in self.sim.observers:
                interval = observer_interval(observer) or 1
                remaining = min(remaining, interval-self.sim.step_count % interval)
            interval = self.binding.log_interval
            if interval is not None:
                remaining = min(remaining,interval-self.sim.step_count % interval)
            self._run_chunk(remaining)
            if interval is not None and self.sim.step_count % interval == 0:
                self.binding.write_logs()
            for observer in due_observers(self.sim.observers, self.sim.step_count):
                notify_observer(observer, self.sim)
                self.plan.validate()
                self.publish_boundary()

    def _run_chunk(self,nsteps):
        import torch
        self.validate()
        origin=cp.cuda.get_current_stream()
        ready=origin.record()
        cp.cuda.Stream.null.wait_event(ready)
        failure = None
        try:
            self.program.run(nsteps,self.sim.step_count,self.sim.time)
        except BaseException as error:
            failure = error
            raise
        finally:
            # Only successfully committed steps advance public counters. Arrays
            # may contain a partial failed step; fresh restoration is required.
            self.sim.step_count=self.program.step_count
            self.sim.time=self.program.time
            done=cp.cuda.Stream.null.record();origin.wait_event(done)
            self._record_force_calls()
            if failure is not None:
                self.sim._hook_error(failure)
                self.sim._failed = True
        if nsteps:
            self._publish()
            self.sim.conditions=self.sim.context.resolve(step=self.sim.step_count-1,time=self.program.last_time)
            self.sim._conditions_clock = (self.sim.step_count - 1, self.program.last_time)

    def _record_force_calls(self):
        calls = self.program.force_calls
        delta = calls - self.last_calls
        self.physical.evaluation_count += delta
        self.binding.record_calls(delta)
        self.last_calls = calls

    def _publish(self):
        if self.public_adapter is not None:
            self.sim.invalidate_caches()
            self.binding.publish(self)
        else:
            self.binding.publish(self)
            self.sim.invalidate_caches()

    @property
    def committed_step(self):
        """Completed step number for the packet available to publish()."""
        return self.program.committed_step

    def committed_values(self):
        """Return independent model outputs ready on the caller's Torch stream."""
        import torch

        device = self.sim.state.r.device.id
        producer = torch.cuda.default_stream(device)
        consumer = torch.cuda.current_stream(device)
        if consumer == producer:
            return self.program.values()
        consumer.wait_stream(producer)
        try:
            return self.program.values()
        finally:
            # Keep native source tensors alive through the copy without recording
            # future allocator work on a caller-owned stream that may be destroyed.
            producer.wait_stream(consumer)

    def refresh_at_current_step(self):
        """Refresh changed geometry at a public boundary without advancing MD.

        The binding calls this from publish_boundary() after finding a change
        in its geometry snapshot. This method validates the plan, uses the
        current clock, and republishes the refreshed packet through publish().
        """
        self.plan.validate()
        origin = cp.cuda.get_current_stream()
        native = cp.cuda.Stream.null
        native.wait_event(origin.record())
        try:
            try:
                self.program.refresh(self.sim.step_count, self.sim.time)
            finally:
                origin.wait_event(native.record())
                self._record_force_calls()
            self._publish()
        except BaseException as error:
            self.sim._hook_error(error)
            self.sim._failed = True
            raise

    def publish_boundary(self):
        self.binding.publish_boundary(self)



def compile_resident(sim,plan):
    reason=native_support(sim,getattr(plan,"native_operator_program",None))
    if reason:
        return None,reason
    import importlib.util
    if importlib.util.find_spec(__package__+'._native_device') is None:
        return None,'Optional current-environment LibTorch extension is not installed'
    import torch
    from . import _native_device
    cuda_major,cuda_minor=map(int,torch.version.cuda.split('.')[:2])
    if (_native_device.cuda_version != cuda_major*1000+cuda_minor*10
            or _native_device.torch_version != torch.__version__.split('+')[0]
            or _native_device.cxx11_abi != torch._C._GLIBCXX_USE_CXX11_ABI):
        raise RuntimeError('Native device extension Torch/ABI mismatch; rebuild in this environment')
    return ResidentExecution(sim,plan,_native_device),None
