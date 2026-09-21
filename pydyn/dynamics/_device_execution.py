"""Opt-in graph segments with private, address-stable device storage."""
from types import SimpleNamespace
import cupy as cp
import numpy as np
from . import _native_chains
from .ensembles import nhc

_PARAMETERS = cp.RawKernel(r'''
extern "C" __global__ void parameters(double* out, double dof, double kt, double units) {
    out[0]=dof; out[1]=kt; out[2]=units;
}
''', 'parameters')


class ThermostatGraph:
    label = 'CUDA Graph: complete NPT thermostat substeps'

    def __init__(self, module, atoms, length, times):
        self.device = cp.cuda.runtime.getDevice()
        self.state = SimpleNamespace(N=atoms, p=cp.ones((atoms, 3)), m=cp.ones(atoms))
        self.chain = SimpleNamespace(eta=cp.zeros(length+1), p_eta=cp.zeros(length+1), Q=cp.ones(length+1))
        self.parameters = cp.asarray([3.*atoms, .026, 1.], dtype=cp.float64)
        self.native = module.ChainExecutor(atoms, length, times)
        self.arrays = (self.state.p, self.state.m, self.chain.eta, self.chain.p_eta, self.chain.Q)
        self.call_count = 0
        self.last_use = None
        origin = cp.cuda.get_current_stream()
        stream = cp.cuda.Stream(non_blocking=True)
        ready = origin.record()
        self.pool = cp.cuda.MemoryPool()
        with stream, cp.cuda.using_allocator(self.pool.malloc):
            stream.wait_event(ready)
            _PARAMETERS((1,), (1,), (self.parameters, np.float64(3*atoms), np.float64(.026), np.float64(1.)))
            # Compilation and allocator warmup run exclusively on scratch data.
            self.native.thermostat(self.state, self.chain, 3.*atoms, .026, 1., self.parameters)
            stream.synchronize()
            stream.begin_capture()
            try:
                self.native.thermostat(self.state, self.chain, 3.*atoms, .026, 1., self.parameters)
            except BaseException:
                # End/invalidate capture before propagating; never use a partial graph.
                try:
                    stream.end_capture()
                except Exception:
                    pass
                raise
            self.graph = stream.end_capture()
        self.buffer_bytes = sum(a.nbytes for a in self.arrays) + self.parameters.nbytes
        # Native retained terms, factor and per-substep reduction outputs.
        self.buffer_bytes += self.pool.total_bytes()

    def __del__(self):
        # A graph can be cleared while its last replay is still queued. Keep all
        # private allocations alive until that replay and copyback have finished.
        event = getattr(self, 'last_use', None)
        if event is not None:
            try:
                event.synchronize()
            except Exception:
                pass  # CUDA teardown/failed-context errors cannot be raised here.

    def thermostat(self, state, chain, dof, kt, units):
        live = (state.p, state.m, chain.eta, chain.p_eta, chain.Q)
        if (state.N != self.state.N or cp.cuda.runtime.getDevice() != self.device
                or any(type(a) is not cp.ndarray or a.dtype != cp.float64
                       or a.shape != b.shape or not a.flags.c_contiguous
                       or a.device.id != self.device for a, b in zip(live, self.arrays))):
            return False
        ranges = sorted((a.data.ptr, a.data.ptr+a.nbytes) for a in live)
        if any(right[0] < left[1] for left, right in zip(ranges, ranges[1:])):
            return False  # Staging must not change overlapping-array semantics.
        current = cp.cuda.get_current_stream()
        if self.last_use is not None:
            current.wait_event(self.last_use)
        # Preserve in-place momentum/chain semantics; no workspace escapes.
        for target, source in zip(self.arrays, live):
            cp.copyto(target, source)
        _PARAMETERS((1,), (1,), (self.parameters, np.float64(dof), np.float64(kt), np.float64(units)))
        self.graph.launch(stream=cp.cuda.get_current_stream())
        for index in (0, 2, 3):
            cp.copyto(live[index], self.arrays[index])
        self.last_use = current.record()
        self.call_count += 1
        return True


def compile_nodes(sim, native_nodes):
    from ._native_execution import load_native
    module = load_native()
    replacements, executors = {}, []
    for index, node in native_nodes.items():
        op, scale = sim.ensemble.op_list[index]
        if type(op) is not nhc.NoseHooverChainThermostatOp or not hasattr(node, 'chain_executor'):
            continue
        times = [c*(sim.dt*scale)/op.tloop for _ in range(op.tloop) for c in nhc.FOURTH_ORDER_COEFFS]
        executor = ResidentThermostatGraph(module, sim.state, sim.state.get_extension(op.thermostat_descriptor, required=True), op.tchain, times)
        apply = _native_chains._thermostat(op, executor, times)
        apply.chain_executor = executor
        replacements[index] = apply
        executors.append(executor)
    return replacements, executors


class ResidentThermostatGraph:
    label = 'Resident CUDA Graph: complete NPT thermostat substeps'

    def __init__(self, module, state, chain, length, times, *, parameters=None):
        self.device = cp.cuda.runtime.getDevice()
        self.state, self.chain = state, chain
        self.parameters = cp.asarray([3.*state.N, .026, 1.], dtype=cp.float64) if parameters is None else parameters
        self.native = module.ChainExecutor(state.N, length, times)
        self.arrays = (state.p, state.m, chain.eta, chain.p_eta, chain.Q)
        self.call_count = 0
        self.pool = cp.cuda.MemoryPool()
        self.graph = module.DeviceGraph()
        stream = cp.cuda.ExternalStream(self.graph.stream_ptr)
        ready = cp.cuda.get_current_stream().record()
        # Warm every shape-dependent reduction on independent arrays.
        dummy = SimpleNamespace(N=state.N, p=cp.ones_like(state.p), m=cp.ones_like(state.m))
        dummy_chain = SimpleNamespace(eta=cp.zeros_like(chain.eta), p_eta=cp.zeros_like(chain.p_eta), Q=cp.ones_like(chain.Q))
        with stream, cp.cuda.using_allocator(self.pool.malloc):
            stream.wait_event(ready)
            _PARAMETERS((1,), (1,), (self.parameters, np.float64(3*state.N), np.float64(.026), np.float64(1.)))
            self.native.thermostat(dummy, dummy_chain, 3.*state.N, .026, 1., self.parameters)
            stream.synchronize()
            self.graph.begin()
            try:
                self.native.thermostat(state, chain, 3.*state.N, .026, 1., self.parameters)
            except BaseException:
                try:
                    self.graph.end()
                except Exception:
                    pass
                raise
            self.graph.end()
        self.buffer_bytes = self.pool.total_bytes() + self.parameters.nbytes

    def __del__(self):
        # DeviceGraph already owns the last-launch event, including C++ replays.
        # Wait through that owner before Python releases captured array storage;
        # do not keep a second CuPy event with a separate GC lifetime.
        graph = getattr(self, 'graph', None)
        if graph is not None:
            try:
                graph.synchronize()
            except Exception:
                pass

    def thermostat(self, state, chain, dof, kt, units):
        live = (state.p, state.m, chain.eta, chain.p_eta, chain.Q)
        if (cp.cuda.runtime.getDevice() != self.device
                or any(a is not b for a, b in zip(live, self.arrays))):
            raise RuntimeError('Resident storage rebound without a device boundary')
        current = cp.cuda.get_current_stream()
        # Parameter writes must also wait for the previous graph's readers.
        self.graph.wait(stream=current)
        _PARAMETERS((1,), (1,), (self.parameters, np.float64(dof), np.float64(kt), np.float64(units)))
        self.graph.launch(stream=current)
        self.call_count += 1
        return True
