"""Preparation and public boundaries for the optional native resident loop."""
import ctypes as ct
import io
from types import SimpleNamespace
import cupy as cp
import numpy as np
from ..constants import Constants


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
            self.graph.begin()
            try:
                self.keep = capture()
            except BaseException:
                try:
                    self.graph.end()
                except Exception:
                    pass
                raise
            self.graph.end()


def observer_interval(observer):
    from .. import observers as builtins
    from ._execution import function
    known = (builtins.TableLogger, builtins.ConsoleLogger, builtins.HistoryRecorder,
             builtins.StateValidator, builtins.TrajectoryWriter, builtins.CheckpointWriter)
    if (type(observer) in known and '__call__' not in vars(observer)
            and function(observer.__call__) is builtins._RESIDENT_INTERVAL_CALL):
        return observer.interval
    return None


def runtime_methods(sim):
    from ._execution import function
    from ..schedules import as_schedule
    sources=[as_schedule(sim.context.target_temp)]
    sources.extend(v.source for v in sim.context.target_stress._schedules.values())
    return (function(sim.context.resolve),function(sim.context.target_stress.resolve),
            tuple(function(s.value_at) for s in sources),
            tuple((function(c.apply),c.removed_dof) for c in sim.context.constraints))


def native_support(sim):
    from ._execution import trusted_evaluator, trusted_hook
    if type(sim.ensemble.force_evaluator).__module__ != "pydyn.sampling.integrations.pydyn":
        return "Native loop requires the built-in NEP + sampling evaluator"
    from ..state import State
    from ..context import SimulationContext, TargetStress, _RESIDENT_RESOLVERS
    from ._execution import function
    if type(sim.state) is not State or type(sim.context) is not SimulationContext or 'resolve' in vars(sim.context):
        return 'Custom state/context execution retains Python boundaries'
    if (type(sim.context.target_stress) is not TargetStress
            or function(sim.context.resolve) is not _RESIDENT_RESOLVERS[0]
            or function(sim.context.target_stress.resolve) is not _RESIDENT_RESOLVERS[1]):
        return 'Overridden context/stress resolution retains Python execution'
    from ..sampling.integrations.pydyn import BiasedForceEvaluator
    from ..forces.nep_force import NEPForceModel
    from ..neighbors.shared import NeighborView, SharedNeighborList
    from cupyx import geterr
    from .ensembles import _work_kernels
    if cp.__version__ != '13.6.0' or geterr()['linalg'] != 'ignore' or not _work_kernels._KNOWN_LU:
        return 'Native captured BLAS requires the verified CuPy 13.6 FP64/LU configuration'
    config=sim.ensemble.barostat
    if any(hasattr(op,'config') and op.config is not config for op,_ in sim.ensemble.op_list):
        return 'Different NPT component configurations retain Python execution'
    first,last=sim.ensemble.op_list[0][0],sim.ensemble.op_list[9][0]
    if (first.ploop,first.pchain)!=(last.ploop,last.pchain):
        return 'Asymmetric pressure chains retain Python execution'
    evaluator = sim.ensemble.force_evaluator
    if type(evaluator) is not BiasedForceEvaluator or not trusted_evaluator(evaluator):
        return 'Native loop requires the built-in NEP + sampling evaluator'
    bias = evaluator.bias
    from ..sampling.integrations.pydyn import _RESIDENT_ORIGINALS as bias_methods
    from ._execution import function
    if any(function(getattr(bias,k)) is not v for k,v in bias_methods.items()):
        return 'Overridden sampling methods retain Python execution'
    from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY
    if (sim.hooks != [bias] or not trusted_hook(bias) or sim.updaters
            or any(type(c) is not RemoveCOMMomentum or function(c.apply) is not _RESIDENT_COM_APPLY for c in sim.context.constraints)):
        return 'Custom hooks/updaters/constraints retain Python execution'
    if getattr(bias.runtime.runner.model,'original_name',None) != 'MaskedMeanDistanceUmbrella':
        return 'Unknown masked model retains Python execution'
    if (bias.runtime.neighbor_protocol != 'masked_pairs_v1' or bias.runtime.config.mode != 'static'
            or bias.runtime.config.cv_size != 1):
        return 'Native static umbrella requires an explicit masked_pairs_v1 artifact'
    from ..schedules import Constant, LinearRamp, as_schedule, _RESIDENT_SCHEDULE_VALUES
    if type(as_schedule(sim.context.target_temp)) not in (Constant, LinearRamp):
        return 'Custom temperature schedule retains Python execution'
    if any(type(v.source) not in (Constant, LinearRamp) for v in sim.context.target_stress._schedules.values()):
        return 'Custom pressure schedule retains Python execution'
    sources=[as_schedule(sim.context.target_temp)]
    sources.extend(v.source for v in sim.context.target_stress._schedules.values())
    if any(function(s.value_at) is not _RESIDENT_SCHEDULE_VALUES[type(s)] for s in sources):
        return 'Overridden schedules retain Python execution'
    physical = evaluator.base.registry.default_model
    if type(physical) is not NEPForceModel or len(evaluator._providers) != 1:
        return 'Native loop requires one NEP provider'
    from ..forces.nep_force import _RESIDENT_ORIGINALS as nep_methods
    if any(function(getattr(physical,k)) is not v for k,v in nep_methods.items()):
        return 'Overridden NEP methods retain Python execution'
    abi=getattr(physical._lib,'pydyn_nep_candidates_abi_version',None)
    if abi is None:
        return 'NEP library has no versioned candidate ABI; rebuild the optional bridge'
    abi.argtypes=[];abi.restype=ct.c_int
    if abi()!=1:
        raise RuntimeError('Incompatible NEP candidate ABI version')
    if physical._candidates is None or physical.neighbor_backend != 'pydyn':
        return 'Native loop requires NEP candidate CSR support'
    if type(physical.neighbor_list) is not NeighborView or type(bias.neighbor_list) is not NeighborView:
        return 'Native loop requires shared checked neighbor views'
    service = physical.neighbor_list.service
    if service is not bias.neighbor_list.service or type(service) is not SharedNeighborList:
        return 'Native loop requires one shared neighbor service'
    master=service._master
    if master is not None and (master.delay,master.every,master.check,master.safety_check)!=(0,1,True,True):
        return 'Custom neighbor rebuild schedules retain Python execution'
    return None


class ResidentExecution:
    def __init__(self, sim, plan, module):
        import torch
        from . import _native_npt
        from ._native_neighbor_kernels import kernel_packet
        from .ensembles import nhc, _drive_kernels
        from .ensembles.barostat_work import external_work_gradient_tensor
        from ..forces.nep_force import _Engine
        from ase.data import atomic_numbers
        self.sim, self.plan = sim, plan
        self.bias = sim.ensemble.force_evaluator.bias
        self.physical = sim.ensemble.force_evaluator.base.registry.default_model
        service = self.physical.neighbor_list.service
        self.service = service
        state = sim.state
        self.barostat = barostat = state.get_extension('mttk_barostat', required=True)
        config = sim.ensemble.barostat
        self.tensors = {}
        def tensor(a):
            return torch.from_dlpack(a)
        arrays = dict(r=state.r, p=state.p, m=state.m, h=state.box,
                      **{n:getattr(barostat,n) for n in ('xi','p_xi','R','box_p','W')})
        self.buffers = dict(force=cp.empty_like(state.r), virial=cp.empty((3,3)),
                            physical_virial=cp.empty((3,3)), energy=cp.empty(()),stress=cp.zeros(6))
        arrays.update(self.buffers)
        arrays.update(thermal0=plan.device_executors[0].parameters,thermal1=plan.device_executors[1].parameters)
        self.engine = _Engine(self.physical._lib, self.physical.model_file, state.N, state.r.device.id)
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
        op,scale = sim.ensemble.op_list[0]
        arrays['barostat_times'] = cp.asarray([c*(sim.dt*scale)/op.ploop for _ in range(op.ploop) for c in nhc.FOURTH_ORDER_COEFFS])
        self.arrays = arrays
        self.tensors = {k:tensor(a) for k,a in arrays.items()}
        kernels,self.kernel_owners = kernel_packet()
        self.neighbors = module.NativeNeighbors(self.tensors['r'],self.tensors['h'],service.cutoff,service.skin,
            self.bias.runtime.config.neighbor_rc,self.bias.runtime.config.max_neighbors,kernels)
        self.neighbors.set_policy({'lammps':0,'deformation':1,'rebuild':2}[service.cell_policy])
        # Warm unrelated state; graph capture queues operations without replaying
        # them on the live trajectory. Keep graph allocations in private pools.
        dummy = state.copy()
        dummy_barostat = dummy.get_extension('mttk_barostat',required=True)
        zero_virial = cp.zeros((3,3))
        self.blas = _native_npt.CaptureBlas()
        # Reuse fixed BLAS/LU scratch so pointer-array setup is outside capture.
        self.blas_scratch = (cp.empty((3,3)),cp.empty(3,dtype=cp.int32),cp.empty((),dtype=cp.int32))
        lu,piv,info=self.blas_scratch
        self.lu_addresses=cp.asarray([lu.data.ptr],dtype=cp.uintp)
        from .ensembles.barostat import CELL_COMPONENTS,COUPLING_COMPONENTS
        dynamic_source=_drive_kernels._update.code.replace(
            'double tx, double ty, double tz,\n double txy, double txz, double tyz', 'const double* target').replace(
            ' const double target[6]={tx,ty,tz,txy,txz,tyz};','')
        self.dynamic_drive=cp.RawKernel(dynamic_source,'box_drive',options=('--fmad=false',))
        active=sum(1<<CELL_COMPONENTS.index(c) for c in config.components)
        coupled=sum(1<<CELL_COMPONENTS.index(c) for c in COUPLING_COMPONENTS[config.couple])
        def drive(s,b,v):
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
                if not _drive_kernels.update(config,v,kinetic,b.box_p,s.N,sim.dt*.5,gradient=gradient,physical=True):
                    raise RuntimeError('Unsupported resident box drive')
            else:
                # Original determinant sign/log/exp order on the same pivoted LU.
                diag=cp.diag(lu)
                changes=cp.count_nonzero(piv != cp.arange(1,4))+cp.count_nonzero(diag < 0)
                signs=((changes % 2)*-2+1).astype(cp.float64)
                logdet=cp.log(cp.abs(diag)).sum()
                volume=cp.abs(cp.where(info>0,0.,signs)*cp.exp(cp.where(info>0,-cp.inf,logdet)))
                self.dynamic_drive((1,),(1,),(v,kinetic,v,volume,b.box_p,np.int32(active),np.int32(coupled),
                    np.int64(s.N),np.float64(sim.dt*.5),np.int32(1),np.int32(1),self.buffers['stress']))
                gradient=volume
            return velocity,raw,kinetic,gradient
        self.drive_segments = [CapturedSegment(_native_npt,lambda:drive(dummy,dummy_barostat,zero_virial),
              lambda:drive(state,barostat,self.buffers['virial'])) for _ in range(2)]
        virial_order = cp.asarray([0,3,4,6,1,5,7,8,2])
        def reduce(e,v):
            energy=e.sum();virial=v.sum(axis=1)[virial_order].reshape(3,3)
            cp.copyto(self.buffers['energy'],energy)
            cp.copyto(self.buffers['physical_virial'],virial)
            return energy,virial,virial_order
        self.reduction = CapturedSegment(_native_npt,lambda:reduce(cp.zeros_like(self.energy),cp.zeros_like(self.virial)),
                                        lambda:reduce(self.energy,self.virial))
        thermal = plan.device_executors
        for segment in thermal:
            segment.parameters[:] = cp.asarray([sim.conditions.particle_dof(state),Constants.kB*sim.conditions.target_temp,Constants.mv2_to_e])
        graphlist = [t.graph for t in thermal]+[t.graph for t in self.drive_segments]+[self.reduction.graph]
        self.constraint_segment=None
        if sim.context.constraints:
            def constrain(s):
                for constraint in sim.context.constraints:
                    constraint.apply(s,sim.conditions)
            self.constraint_segment=CapturedSegment(_native_npt,lambda:constrain(dummy),lambda:constrain(state))
            graphlist.append(self.constraint_segment.graph)
        artifact = io.BytesIO();torch.jit.save(self.bias.runtime.runner.model,artifact)
        bridge = [ct.cast(self.physical._candidates,ct.c_void_p).value,
                  ct.cast(self.physical._lib.pydyn_nep_error,ct.c_void_p).value,self.engine.ptr]
        axes = [config.components.index(a) if a in config.components else -1 for a in ('x','y','z')]
        from ..sampling.masked import native_umbrella_parameters
        parameters = native_umbrella_parameters(self.bias.runtime.runner.model)
        self.sampling_implementation = ('Active-prefix umbrella CUDA graph' if parameters is not None
                                        else 'LibTorch masked umbrella forward/forces/full virial')
        self.program = module.ResidentProgram(self.tensors,self.bias.runtime.state,graphlist,self.neighbors,
            artifact.getvalue(),bridge,axes,sim.dt,Constants.e_to_mv2,Constants.kB*sim.conditions.target_temp,
            sim.conditions.particle_dof(state),Constants.mv2_to_e,barostat.pressure_dof,op.pchain,[] if parameters is None else list(parameters))
        self.program.set_schedules(self.schedules())
        self.model_state={k:v.detach().clone() for k,v in self.bias.runtime.runner.model.state_dict().items()}
        self.model_graph=tuple((n,str(m.forward.graph)) for n,m in self.bias.runtime.runner.model.named_modules())
        self.frozen = self.key()
        self.last_calls = 0
        self.buffer_bytes = sum(a.nbytes for a in self.buffers.values())+sum(x.pool.total_bytes() for x in self.drive_segments+[self.reduction])
        cp.cuda.get_current_stream().synchronize()

    def schedules(self):
        from ..schedules import as_schedule,Constant
        def encode(source,factor):
            s=as_schedule(source)
            return ([s.value,s.value,0.,0.,factor] if type(s) is Constant
                    else [s.start,s.stop,s.start_time,s.end_time,factor])
        stress=self.sim.context.target_stress._schedules
        return [encode(self.sim.context.target_temp,Constants.kB)]+[
            encode(stress[k].source,stress[k].factor) if k in stress else [0.,0.,0.,0.,1.]
            for k in ('x','y','z','xy','xz','yz')]

    def key(self):
        # Freeze captured scalar/configuration inputs, not evolving state arrays.
        b=self.bias; p=self.physical; s=self.service
        from ..forces.nep_force import _RESIDENT_ORIGINALS as nep_methods
        from ..sampling.integrations.pydyn import _RESIDENT_ORIGINALS as bias_methods
        from ._execution import function
        model=b.runtime.runner.model
        vectors=getattr(model,'vectors',None)
        model_configuration=(getattr(model,'center',None),getattr(model,'stiffness',None),
                             getattr(vectors,'use_internal_dtype',None),getattr(vectors,'internal_dtype',None))
        return (model_configuration,runtime_methods(self.sim),self.sim.context.target_temp,repr(self.sim.context.target_stress._schedules),
                tuple(id(function(getattr(p,k))) for k in nep_methods),
                tuple(id(function(getattr(b,k))) for k in bias_methods),
                (s._master.delay,s._master.every,s._master.check,s._master.safety_check) if s._master is not None else None,
                p.cache_parameter_key(),id(p._candidates), b.runtime.fingerprint,id(b.runtime.runner.model),
                b.runtime.config, s.cutoff,s.skin,s.cell_policy,
                self.barostat.reference_hydrostatic_pressure,
                tuple((name,tuple((k,repr(v)) for k,v in sorted(vars(ext).items())
                                 if not isinstance(v,cp.ndarray))) for name,ext in self.sim.state.iter_extensions()),
                tuple((id(o),getattr(o,'interval',None)) for o in self.sim.observers))

    def validate(self):
        import torch
        if cp.cuda.runtime.getDevice()!=self.sim.state.r.device.id:
            raise RuntimeError("Current CUDA device differs from resident state")
        current=self.bias.runtime.runner.model.state_dict()
        graphs=tuple((n,str(m.forward.graph)) for n,m in self.bias.runtime.runner.model.named_modules())
        if (graphs!=self.model_graph or current.keys()!=self.model_state.keys()
                or any(not torch.equal(current[k],v) for k,v in self.model_state.items())):
            raise RuntimeError('Native sampling model changed; call prepare() again')
        if self.key()!=self.frozen:
            raise RuntimeError('Native configuration changed; call prepare() again')
        if self.bias.runtime.last_step!=self.sim.step_count:
            raise RuntimeError('Native MD and sampling clocks diverged')

    def run(self,nsteps):
        from operator import index
        nsteps = index(nsteps)
        if nsteps <= 0:
            return
        stop = self.sim.step_count + nsteps
        while self.sim.step_count < stop:
            remaining = stop-self.sim.step_count
            for observer in self.sim.observers:
                interval = observer_interval(observer) or 1
                remaining = min(remaining, interval-self.sim.step_count % interval)
            runtime = self.bias.runtime
            if runtime.log_dir is not None:
                interval = runtime.config.log_interval
                remaining = min(remaining,interval-self.sim.step_count % interval)
            self._run_chunk(remaining)
            if runtime.log_dir is not None and self.sim.step_count % runtime.config.log_interval == 0:
                runtime._write_logs(runtime.current)
            for observer in self.sim.observers:
                interval = observer_interval(observer)
                if interval is None or self.sim.step_count % interval == 0:
                    observer(self.sim)
                    self.plan.validate()
                    self.publish_boundary()

    def _run_chunk(self,nsteps):
        import torch
        self.validate()
        origin=cp.cuda.get_current_stream()
        ready=origin.record()
        cp.cuda.Stream.null.wait_event(ready)
        try:
            self.program.run(nsteps,self.sim.step_count,self.sim.time)
        finally:
            # Include partial-step counter semantics on failure. The caller locks
            # the trajectory; it must never replay the reference implementation.
            self.sim.step_count=self.program.step_count
            self.sim.time=self.program.time
            done=cp.cuda.Stream.null.record();origin.wait_event(done)
            delta=self.program.force_calls-self.last_calls
            self.physical.evaluation_count+=delta
            self.bias.runtime.model_calls+=delta
            self.last_calls=self.program.force_calls
        if nsteps:
            self._publish()
            self.sim.conditions=self.sim.context.resolve(step=self.sim.step_count-1,time=self.program.last_time)

    def _publish(self):
        import torch
        origin=cp.cuda.get_current_stream()
        with torch.cuda.stream(torch.cuda.default_stream()):
            values=self.program.values()
            self.bias.runtime._validate_values(values)
            self.bias.runtime.current={k:v.clone() for k,v in values.items()}
            self.bias.runtime.last_step=self.program.committed_step
            self.bias.runtime.revision=self.program.committed_step+1
            self.bias._set_results(values)
        self.bias._remember_geometry(self.sim.state)
        self.bias._active,self.bias._dirty,self.bias._pending=False,False,None
        self.sim.invalidate_caches()

    def publish_boundary(self):
        # Static umbrella has no deposit history. An allowed boundary geometry
        # edit refreshes the current packet without advancing its commit clock.
        from ..sampling.integrations._geometry import geometry_matches
        if geometry_matches(self.sim.state,self.bias._geometry):
            return
        self.validate()
        origin=cp.cuda.get_current_stream()
        cp.cuda.Stream.null.wait_event(origin.record())
        try:
            self.program.refresh(self.sim.step_count,self.sim.time)
        finally:
            origin.wait_event(cp.cuda.Stream.null.record())
            delta=self.program.force_calls-self.last_calls
            self.physical.evaluation_count+=delta;self.bias.runtime.model_calls+=delta
            self.last_calls=self.program.force_calls
        self._publish()



def compile_resident(sim,plan):
    reason=native_support(sim)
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
