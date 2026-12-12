"""Fixed-address HotPP inference for the native operator loop.

Capture on a private runtime shell. A normal provider call (e.g. an observer)
can resize its own graph without replacing the executable used by the loop.
"""
from copy import copy
from inspect import getattr_static
import sys

import cupy as cp


def is_hotpp(provider):
    module = sys.modules.get("pydyn.forces.hotpp_force")
    return module is not None and type(provider) is getattr(module, "OptimizedMiaoForceModel", None)


def _original(instance, methods):
    return all(getattr_static(instance, name, None) is method for name, method in methods.items())


def unsupported(provider, sim):
    import torch
    from hotpp.inference import PreparedInference
    from ..forces.hotpp_force import _RESIDENT_ORIGINALS
    from ..forces.properties import FORCES, VIRIAL
    from ..neighbors.shared import NeighborView, SharedNeighborList, _BATCH_DEFINITIONS
    from .compiler.npt import pressure_config

    runtime = provider.runtime
    if (not _original(provider, _RESIDENT_ORIGINALS)
            or tuple(provider.implemented_properties) != provider.runtime_properties
            or provider.model_dtype != torch.float32 or provider.result_dtype != cp.float64):
        return "Overridden HotPP provider retains checked execution"
    if type(runtime) is not PreparedInference or not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec"):
        return "HotPP resident requires PreparedInference and a Torch CUDA graph executable"
    if (not runtime.staged_inputs or getattr(runtime, "_lr_source", None) is not None
            or not getattr(runtime, "distribute_padding", False)
            or runtime.model_dtype != torch.float32 or runtime.model_device.index != sim.state.r.device.id
            or torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled() or runtime.cutoff != provider.cutoff
            or set(runtime.static_input_keys) != {"atomic_number", "batch", "scaling", "n_atoms"}
            or tuple(runtime.properties) != tuple(provider.property_map[p] for p in provider.runtime_properties)):
        return "HotPP resident requires short-range staged FP32 inference with distributed padding"
    if FORCES not in provider.runtime_properties or (
            pressure_config(sim) is not None and VIRIAL not in provider.runtime_properties):
        return "HotPP resident requires forces and, for pressure integration, virial"
    view = provider.neighbor_list
    if (type(view) is not NeighborView or type(view.service) is not SharedNeighborList
            or not _original(view, _BATCH_DEFINITIONS[NeighborView])
            or not _original(view.service, _BATCH_DEFINITIONS[SharedNeighborList])
            or view._request != provider.neighbor_request()
            or view.service._requests.get(view.name) != view._request
            or view.service.cutoff < provider.cutoff):
        return "HotPP resident requires a matching full SharedNeighborList view"
    return None


def signature(provider):
    """Freeze the actual inference sources, including in-place parameter edits."""
    from ..forces.hotpp_force import _RESIDENT_ORIGINALS
    rt = provider.runtime
    view = provider.neighbor_list
    return (id(provider), id(rt), id(rt.model), id(provider.model), provider.resident_edge_capacity,
            view.name, id(view), id(view.service), view._request,
            tuple(id(getattr_static(provider, name, None)) for name in _RESIDENT_ORIGINALS),
            tuple(rt.properties), rt.capacity_factor, rt.capacity_multiple,
            getattr(rt, "backend", "fast"), getattr(rt, "radial_table", False),
            getattr(rt, "compensated", False),
            tuple((id(t), t.data_ptr(), t._version) for m in (provider.model, rt.model)
                  for t in (*m.parameters(), *m.buffers())))


class HotPPGraph:
    def __init__(self, provider, dummy):
        import torch
        provider._validate_state(dummy)
        rt = copy(provider.runtime)
        rt.graph = rt.key = None
        rt.capacity = rt.captures = 0
        # No writes into the provider's checked-input cache or the trajectory.
        i, j, offsets = provider.neighbor_list.find_neighbor(dummy)
        capacity = provider.resident_edge_capacity
        if capacity is not None:
            if i.size > capacity:
                raise ValueError(f"Initial HotPP edges {i.size} exceed resident_edge_capacity={capacity}")
            rt.capacity_multiple = capacity
            rt.capacity_factor = 1.0
        inputs = provider._build_static_inputs(dummy)
        inputs.update(idx_i=torch.from_dlpack(i), idx_j=torch.from_dlpack(j),
                      coordinate=torch.from_dlpack(dummy.r), offset=torch.from_dlpack(offsets))
        with torch.enable_grad():
            rt(inputs)
        replay = rt.graph
        expected = {"atomic_number", "n_atoms", "batch", "scaling", "idx_i", "idx_j", "coordinate", "offset"}
        if (replay is None or set(replay.inputs) != expected or replay.padding_indices is None
                or not isinstance(replay.graph, torch.cuda.CUDAGraph)):
            raise RuntimeError("Incompatible HotPP fixed-buffer replay interface")
        self.replay = replay
        self.capacity = rt.capacity
        self.label = f"HotPP {getattr(rt, 'backend', 'fast')} CUDA Graph"
        self.tensors = {"hp_" + name: replay.inputs[key].detach() for name, key in (
            ("i", "idx_i"), ("j", "idx_j"), ("coordinate", "coordinate"), ("offset", "offset"))}
        shapes = {"energy": (1,), "forces": (dummy.N, 3), "virial": (1, 3, 3)}
        for name in rt.properties:
            value = replay.outputs[name + "_p"].detach()
            if (tuple(value.shape) != shapes[name] or value.dtype not in (torch.float32, torch.float64)
                    or value.device != rt.model_device or not bool(torch.isfinite(value).all())):
                raise RuntimeError(f"Invalid HotPP graph output {name}: {value.shape}, {value.dtype}")
            self.tensors["hp_" + name] = value
        # Finish the private warmup before C++ starts on the default stream.
        torch.cuda.current_stream().synchronize()


def add_kernels(owners):
    # Same FP64 order as neighbors._image_kernels.image_geometry. The scan
    # compacts only strict physical edges. Every unused slot gets a legal
    # self-loop with a displacement beyond cutoff, as in PreparedInference.
    for name in ("hotpp_count", "hotpp_pack"):
        owners[name] = cp.RawKernel(_SOURCE, name, options=("--fmad=false",))


_SOURCE = r"""
using I = long long;
__device__ double shift(I e, int k, const I* im, const double* h) {
    return (im[3*e]*h[k] + im[3*e+1]*h[3+k]) + im[3*e+2]*h[6+k];
}
extern "C" __global__ void hotpp_count(I edges, const int* src, const int* dst,
    const I* im, const double* r, const double* h, double cutoff2, I* flags) {
    I e = (I)blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= edges) return;
    double d[3];
    for (int k=0; k<3; ++k)
        d[k] = (r[3LL*dst[e]+k] - r[3LL*src[e]+k]) + shift(e,k,im,h);
    flags[e+1] = (d[0]*d[0] + d[1]*d[1]) + d[2]*d[2] < cutoff2;
}
extern "C" __global__ void hotpp_pack(I edges, I limit, I active, I n,
    const int* src, const int* dst, const I* im, const double* h,
    const I* prefix, I* i, I* j, float* offset, float pad) {
    I e = (I)blockIdx.x*blockDim.x + threadIdx.x;
    if (e < edges && prefix[e+1] != prefix[e]) {
        I out = prefix[e];
        i[out] = src[e];
        j[out] = dst[e];
        for (int k=0; k<3; ++k) offset[3*out+k] = (float)shift(e,k,im,h);
    }
    if (e >= active && e < limit) {
        i[e] = j[e] = e % n;
        offset[3*e] = pad;
        offset[3*e+1] = offset[3*e+2] = 0.f;
    }
}
"""
