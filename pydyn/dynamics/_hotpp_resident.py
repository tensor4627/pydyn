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
    if type(runtime) is not PreparedInference:
        return "HotPP resident requires PreparedInference"
    if provider._checkpoint_inference_options["backend"] == "native_cuda":
        try:
            provider._check_native_options()
        except ValueError as error:
            return str(error)
        native = runtime.native
        if (not callable(getattr(runtime, "fresh_native", None))
                or not callable(getattr(native, "raw_cuda_graph_exec", None))
                or getattr_static(runtime, "fresh_native") is not PreparedInference.fresh_native
                or getattr_static(native, "raw_cuda_graph_exec") is not type(native).raw_cuda_graph_exec
                or not callable(getattr(native, "fresh", None))
                or getattr_static(native, "fresh") is not type(native).fresh):
            return "HotPP native_cuda resident requires the original private replay interface"
    elif (getattr(runtime, "backend", None) == "native_cuda"
          or not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec")):
        return "HotPP resident requires a matching Torch CUDA graph executable"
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
            getattr(rt, "compensated", False), id(getattr(rt, "native", None)),
            provider.native_bridge, provider.native_cell_cache, provider.native_displacement,
            tuple((id(t), t.data_ptr(), t._version) for m in (provider.model, rt.model)
                  for t in (*m.parameters(), *m.buffers())))


class _NativeReplay:
    """ResidentProgram keeps this owner alive through its last launch event."""

    def __init__(self, rt, n):
        import torch
        native = rt.native
        self.runtime = rt
        self.graph = native
        self.inputs, self.outputs = native.inputs, native.outputs
        cap = rt.capacity
        geometry = getattr(native, "geometry_dtype", torch.float32)
        if geometry not in (torch.float32, torch.float64):
            raise RuntimeError("Unsupported native_cuda geometry precision")
        schema = {"atomic_number": ((n,), torch.int64), "coordinate": ((n, 3), geometry),
                  "idx_i": ((cap,), torch.int64), "idx_j": ((cap,), torch.int64),
                  "offset": ((cap, 3), geometry)}
        if "virial" in rt.properties:
            schema["scaling"] = ((1, 3, 3), torch.float32)
        if (set(self.inputs) != set(schema) or cap < 1 or cap != native.capacity
                or native.captures != 1 or not native.raw_cuda_graph_exec()):
            raise RuntimeError("Incompatible native_cuda fixed-buffer replay interface")
        for key, (shape, dtype) in schema.items():
            t = self.inputs[key]
            if (tuple(t.shape) != shape or t.dtype != dtype or t.device != rt.model_device
                    or not t.is_contiguous()):
                raise RuntimeError(f"Invalid native_cuda graph input {key}")
        for name in rt.properties:
            value = self.outputs[name + "_p"]
            dtype = torch.float64 if name == "energy" else torch.float32
            if value.dtype != dtype or not value.is_contiguous():
                raise RuntimeError(f"Invalid native_cuda graph output {name}")
        self._frozen = self._identity()

    def _identity(self):
        # ResidentProgram borrows the executable pointer, and its C++ input
        # tensor views must still name the exact buffers captured by HotPP.
        return (self.graph.captures, self.graph.raw_cuda_graph_exec(),
                tuple((k, t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)
                      for buffers in (self.graph.inputs, self.graph.outputs)
                      for k, t in buffers.items()),
                tuple(self.graph.inputs[k]._version for k in ("atomic_number", "scaling")
                      if k in self.graph.inputs))

    def validate(self):
        if self.runtime.native is not self.graph or self._identity() != self._frozen:
            raise RuntimeError("HotPP private native_cuda graph changed; call prepare() again")


class HotPPGraph:
    def __init__(self, provider, dummy):
        import torch
        provider._validate_state(dummy)
        source = provider.runtime
        is_native = getattr(source, "backend", None) == "native_cuda"
        if is_native:
            # A shallow copy would also copy the observer's native executable
            # and its finalizer. Request an independent owner before warm-up.
            from hotpp.native_cuda import NativeInference
            rt = source.fresh_native()
            if (type(rt) is not type(source) or rt is source or rt.model is not source.model
                    or type(rt.native) is not NativeInference or rt.native is source.native
                    or getattr(rt.native, "radial_table", "inline") != source.radial_table
                    or rt.native.compensated != source.compensated
                    or rt.native.captures or rt.native.capacity):
                raise RuntimeError("HotPP native_cuda requires an independent private runtime")
        else:
            rt = copy(source)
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
        if is_native:
            replay = _NativeReplay(rt, dummy.N)
        else:
            replay = rt.graph
            expected = {"atomic_number", "n_atoms", "batch", "scaling", "idx_i", "idx_j", "coordinate", "offset"}
            if (replay is None or set(replay.inputs) != expected or replay.padding_indices is None
                    or not isinstance(replay.graph, torch.cuda.CUDAGraph)):
                raise RuntimeError("Incompatible HotPP fixed-buffer replay interface")
        self.replay = replay
        self.capacity = rt.capacity
        self.geometry64 = is_native and replay.inputs["coordinate"].dtype == torch.float64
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

    def validate(self):
        if isinstance(self.replay, _NativeReplay):
            self.replay.validate()


def select_bridge(module, provider, cv_size):
    if getattr(provider.runtime, "backend", "fast") != "native_cuda":
        return False, "requires native_cuda"
    if not provider.native_bridge:
        return False, "disabled by native_bridge=False"
    if cv_size:
        return False, "sampling retains checked replay and bias validation"
    if (getattr(module, "hotpp_native_bridge_abi", None) != 1
            or not hasattr(getattr(module, "ResidentProgram", None), "enable_hotpp_native_bridge")):
        return False, "native I/O extension unavailable, using HotPP replay ABI 1"
    return True, "native_cuda device packing and grouped status checks"


def select_cell_cache(module, provider, bridge):
    if not bridge:
        return False, "requires active native_cuda I/O bridge"
    if not provider.native_cell_cache:
        return False, "disabled by native_cell_cache=False"
    if (getattr(module, "hotpp_cell_cache_abi", None) != 1
            or not hasattr(getattr(module, "ResidentProgram", None), "enable_hotpp_cell_cache")):
        return False, "cell cache extension unavailable, validating cell on host each time"
    return True, "exact FP64 comparison with the last validated cell"


def select_displacement(module, provider, cell_cache):
    if not cell_cache:
        return False, "requires active HotPP cell cache"
    if not provider.native_displacement:
        return False, "disabled by native_displacement=False"
    if (getattr(module, "hotpp_displacement_abi", None) != 1
            or not hasattr(getattr(module, "ResidentProgram", None), "enable_hotpp_displacement")):
        return False, "combined check unavailable, using separate Verlet reduction"
    return True, "combine when current, validated and rebuild cells match exactly"


def add_kernels(owners, native_bridge=False, cell_cache=False, displacement=False, *, geometry64=False):
    # Same FP64 order as neighbors._image_kernels.image_geometry. The scan
    # compacts only strict physical edges. Every unused slot gets a legal
    # self-loop with a displacement beyond cutoff, as in PreparedInference.
    source = ("using Geometry = double;\n" if geometry64 else "using Geometry = float;\n") + _SOURCE
    for name in ("hotpp_count", "hotpp_pack"):
        owners[name] = cp.RawKernel(source, name, options=("--fmad=false",))
    if native_bridge:
        for name in ("hotpp_native_pack", "hotpp_state", "hotpp_geometry", "hotpp_publish"):
            owners[name] = cp.RawKernel(source + _NATIVE, name, options=("--fmad=false",))
        if cell_cache:
            owners["hotpp_cell_geometry"] = cp.RawKernel(_CELL_CHECK, "hotpp_cell_geometry",
                                                         options=("--fmad=false",))
            if displacement:
                owners["hotpp_displacement_geometry"] = cp.RawKernel(
                    _DISPLACEMENT_CHECK, "hotpp_displacement_geometry", options=("--fmad=false",))


_DISPLACEMENT_CHECK = r"""
extern "C" __global__ void hotpp_displacement_geometry(
    long long n, const double* r, const double* h, const double* validated,
    const double* reference, double threshold2, int* status) {
    const long long k = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = 0;
    if (k < 9) {
        if (!isfinite(h[k])) bits |= 1;
        if (h[k] != validated[k]) bits |= 2;
    }
    if (k < n) {
        const double x = r[3*k], y = r[3*k+1], z = r[3*k+2];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z)) bits |= 1;
        const double dx = __dsub_rn(x, reference[3*k]);
        const double dy = __dsub_rn(y, reference[3*k+1]);
        const double dz = __dsub_rn(z, reference[3*k+2]);
        // Match the separately rounded FP64 delta and square tensors. For
        // three nonnegative terms there are only three binary sum orders.
        const double a = __dmul_rn(dx,dx);
        const double b = __dmul_rn(dy,dy);
        const double c = __dmul_rn(dz,dz);
        const double abc = __dadd_rn(__dadd_rn(a,b),c);
        const double bca = __dadd_rn(__dadd_rn(b,c),a);
        const double cab = __dadd_rn(__dadd_rn(c,a),b);
        if (abc > threshold2 && bca > threshold2 && cab > threshold2)
            bits |= 4;  // All reductions require rebuilding.
        else if (abc >= threshold2 || bca >= threshold2 || cab >= threshold2)
            bits |= 8;  // Exact boundary or ambiguity: use original >= test.
    }
    if (bits) atomicOr(status, bits);
}
"""


_CELL_CHECK = r"""
extern "C" __global__ void hotpp_cell_geometry(long long n, const double* r, const double* h,
                                              const double* validated, int* status) {
    const long long k = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = k < 3*n && !isfinite(r[k]) ? 1 : 0;
    if (k < 9) {
        const double current = h[k];
        if (!isfinite(current)) bits |= 1;
        if (!validated || current != validated[k]) bits |= 2;
    }
    if (bits) atomicOr(status, bits);
}
"""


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
    const I* prefix, I* i, I* j, Geometry* offset, float pad) {
    I e = (I)blockIdx.x*blockDim.x + threadIdx.x;
    if (e < edges && prefix[e+1] != prefix[e]) {
        I out = prefix[e];
        i[out] = src[e];
        j[out] = dst[e];
        for (int k=0; k<3; ++k) offset[3*out+k] = Geometry(shift(e,k,im,h));
    }
    if (e >= active && e < limit) {
        i[e] = j[e] = e % n;
        offset[3*e] = pad;
        offset[3*e+1] = offset[3*e+2] = 0.f;
    }
}
"""


_NATIVE = r"""
// The count is a sum of {0,1} flags over at most INT_MAX candidates.
// If edges > limit, C++ has checked this exact prefix before launch.
extern "C" __global__ void hotpp_native_pack(I edges, I limit, I n,
    const int* src, const int* dst, const I* im, const double* h,
    const I* prefix, I* i, I* j, Geometry* offset, float pad,
    const double* r, Geometry* coordinates) {
    const I e = (I)blockIdx.x*blockDim.x + threadIdx.x;
    const I active = prefix[edges];
    if (active < 0 || active > limit) return;
    if (e < n) {
        for (int k=0; k<3; ++k) coordinates[3*e+k] = Geometry(r[3*e+k]);
    }
    if (e < edges && prefix[e+1] != prefix[e]) {
        const I out = prefix[e];
        i[out] = src[e];
        j[out] = dst[e];
        for (int k=0; k<3; ++k) offset[3*out+k] = Geometry(shift(e,k,im,h));
    }
    if (e >= active && e < limit) {
        i[e] = j[e] = e % n;
        offset[3*e] = pad;
        offset[3*e+1] = offset[3*e+2] = 0.f;
    }
}

extern "C" __global__ void hotpp_state(I n, const double* p, const double* m, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = k < 3*n && !isfinite(p[k]) ? 1 : 0;
    if (k < n) {
        if (!isfinite(m[k])) bits |= 2;
        if (!(m[k] > 0.)) bits |= 4;
    }
    if (bits) atomicOr(flag, bits);
}

extern "C" __global__ void hotpp_geometry(I n, const double* r, const double* h,
    const double* sr, const double* sh, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    if ((k < 3*n && (sr ? r[k] != sr[k] : !isfinite(r[k]))) ||
        (k < 9 && (sh ? h[k] != sh[k] : !isfinite(h[k])))) atomicOr(flag, 1);
}

// Read all physical outputs and materialize independent FP64 arrays.
// Only the no-bias route can copy directly into both physical and total.
extern "C" __global__ void hotpp_publish(I n, const double* energy, const float* f,
    const float* v, double* dst_e, double* dst_f, double* dst_v,
    double* total_f, double* total_v, const double* r, const double* h,
    double* sr, double* sh, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = 0;
    if (k == 0) {
        *dst_e = *energy;
        if (!isfinite(*energy)) bits |= 1;
    }
    if (k < 3*n) {
        dst_f[k] = total_f[k] = (double)f[k];
        sr[k] = r[k];
        if (!isfinite(f[k])) bits |= 2;
    }
    if (k < 9) {
        const double value = v ? (double)v[k] : 0.;
        dst_v[k] = total_v[k] = value;
        sh[k] = h[k];
        if (!isfinite(value)) bits |= 4;
    }
    if (bits) atomicOr(flag, bits);
}
"""
