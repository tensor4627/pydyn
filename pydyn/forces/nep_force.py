"""GPUMD native NEP CUDA backend for CuPy-resident PyDyn states."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import weakref

import cupy as cp
import numpy as np
from ase.data import atomic_numbers

from .base import ForceModel
from .checkpoint import neighbor_identity
from .cache import GEOMETRY_FIELDS, InputSnapshot, exact_equal, neighbor_parameter_key
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class _Engine:
    def __init__(self, lib, model, n, device):
        self.lib, self.device = lib, device
        self.ptr = lib.pydyn_nep_create(os.fsencode(model), n)
        if not self.ptr:
            raise RuntimeError(lib.pydyn_nep_error().decode())
        self._finalizer = weakref.finalize(self, self._destroy, lib, self.ptr, device)

    @staticmethod
    def _destroy(lib, ptr, device):
        with cp.cuda.Device(device):
            cp.cuda.Stream.null.synchronize()
            lib.pydyn_nep_destroy(ptr)

    def array(self, which, shape):
        size = int(np.prod(shape)) * 8
        memory = cp.cuda.UnownedMemory(self.lib.pydyn_nep_buffer(self.ptr, which), size, self)
        return cp.ndarray(shape, dtype=cp.float64, memptr=cp.cuda.MemoryPointer(memory, 0))


class NEPForceModel(ForceModel):
    """Ordinary NEP3/4/5 (+ZBL), using the actual GPUMD CUDA implementation.

    ``library`` is built by tools/build_nep_backend.py. Results are GPU arrays.
    Force results are borrowed views, valid until the next evaluation; copy to
    retain them. Each instance owns one engine and must not be used concurrently.

    ``fixed_cell=True`` opts into a static species/cell/PBC contract only for
    ``compute_fresh``. Call ``compute`` after external edits to refresh metadata.
    The ordinary compute path always accepts changing cells (including NPT).
    Ordinary calls cache the complete E/F/virial packet against exact geometry.
    ``publish_fresh_cache=True`` also snapshots fresh calls for ordinary readers;
    the default keeps the dedicated fresh path free of snapshot overhead.
    GPUMD uses the legacy default CUDA stream; other streams are rejected.
    """
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    geometry_only = True
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()

    def __init__(self, model_file="nep.txt", *, library=None, fixed_cell=False,
                 publish_fresh_cache=False, device_box=True, neighbor_list=None,
                 neighbor_backend="auto"):
        super().__init__()
        self.model_file = str(Path(model_file).resolve(strict=True))
        self._model_bytes = Path(self.model_file).read_bytes()
        self._checkpoint_model_sha256 = hashlib.sha256(self._model_bytes).hexdigest()
        lines = self._model_bytes.decode().splitlines()
        header = lines[0].split()
        if not header or header[0] not in {f"nep{v}{s}" for v in (3, 4, 5) for s in ("", "_zbl")}:
            raise ValueError("Only ordinary NEP3/4/5 and ZBL models are supported")
        self.symbols = header[2:]
        if (int(header[1]) != len(self.symbols) or len(set(self.symbols)) != len(self.symbols)
                or any(s not in atomic_numbers for s in self.symbols)):
            raise ValueError("Invalid NEP element header")
        cutoff_line = next((line.split() for line in lines if line.split()[:1] == ["cutoff"]), [])
        if len(cutoff_line) < 5:
            raise ValueError("Invalid NEP cutoff declaration")
        self.cutoff = float(np.max(np.asarray(cutoff_line[1:-2], dtype=np.float32)))
        if not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("NEP cutoff must be finite and positive")
        # Native neighbor membership uses FP32 distance arithmetic. A small
        # outward candidate guard prevents FP64 prefiltering from losing those edges.
        self.neighbor_cutoff = self.cutoff * (1 + 8*np.finfo(np.float32).eps)
        path = library or os.environ.get("PYDYN_NEP_LIBRARY")
        if path is None:
            raise ValueError("Build tools/build_nep_backend.py and set library= or PYDYN_NEP_LIBRARY")
        self._lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        signatures = {
            "create": ([ct.c_char_p, ct.c_int], ct.c_void_p),
            "destroy": ([ct.c_void_p], None),
            "configure": ([ct.c_void_p] * 4, ct.c_int),
            "buffer": ([ct.c_void_p, ct.c_int], ct.c_void_p),
            "compute": ([ct.c_void_p, ct.c_void_p], ct.c_int),
            "error": ([], ct.c_char_p),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self._lib, "pydyn_nep_" + name)
            fn.argtypes, fn.restype = args, result
        # Older libraries remain supported; rebuild to avoid re-uploading types
        # when only the NPT cell changes.
        self._configure_cell = getattr(self._lib, "pydyn_nep_configure_cell", None)
        if self._configure_cell is not None:
            self._configure_cell.argtypes = [ct.c_void_p] * 3
            self._configure_cell.restype = ct.c_int
        self._configure_device_cell = (getattr(self._lib, "pydyn_nep_configure_device_cell", None)
                                       if device_box else None)
        if self._configure_device_cell is not None:
            self._configure_device_cell.argtypes = [ct.c_void_p] * 4
            self._configure_device_cell.restype = ct.c_int
        self._external = getattr(self._lib, "pydyn_nep_compute_external", None)
        self._candidates = getattr(self._lib, "pydyn_nep_compute_candidates", None)
        if self._candidates is not None:
            self._candidates.argtypes = [ct.c_void_p]*6 + [ct.c_int]
            self._candidates.restype = ct.c_int
        if neighbor_backend not in ("auto", "pydyn", "gpumd"):
            raise ValueError("neighbor_backend must be auto, pydyn or gpumd")
        self.neighbor_backend = ("pydyn" if self._external is not None else "gpumd") if neighbor_backend == "auto" else neighbor_backend
        if neighbor_list is not None and self.neighbor_backend != "pydyn":
            raise ValueError("External neighbors require a rebuilt library and neighbor_backend='pydyn'")
        if self.neighbor_backend == "pydyn" and self._external is None:
            raise ValueError("Rebuild the native NEP library for external neighbors")
        if self._external is not None:
            self._external.argtypes, self._external.restype = [ct.c_void_p]*5 + [ct.c_int], ct.c_int
            self._lib.pydyn_nep_configure_types.argtypes = [ct.c_void_p]*2
            self._lib.pydyn_nep_configure_types.restype = ct.c_int
        self.neighbor_list = neighbor_list
        self._auto_neighbor_list = None
        self.fixed_cell = bool(fixed_cell)
        self.publish_fresh_cache = bool(publish_fresh_cache)
        self._engine = None
        self._bound_state = None
        self._metadata = None
        self.evaluation_count = 0
        self.type_mapping_count = 0
        self.configuration_count = 0

    def checkpoint_identity(self):
        neighbors = (None if self.neighbor_list is self._auto_neighbor_list
                     else neighbor_identity(self.neighbor_list))
        return {"artifact_sha256": self._checkpoint_model_sha256,
                "neighbor_backend": self.neighbor_backend, "device_box": self.uses_device_box,
                "native_candidates": self._candidates is not None, "fixed_cell": self.fixed_cell,
                "cutoff": self.cutoff, "neighbor_cutoff": self.neighbor_cutoff,
                "symbols": self.symbols, "neighbors": neighbors}

    def _new_engine(self, n, device):
        # The native parser only accepts paths. Give every lazy engine the
        # exact bytes consumed by the Python parser, even after a file update.
        with TemporaryDirectory(prefix="pydyn-nep-") as directory:
            path = Path(directory) / "nep.txt"
            path.write_bytes(self._model_bytes)
            return _Engine(self._lib, path, n, device)

    @property
    def uses_device_box(self):
        """Whether the loaded library supports the enabled GPU box path."""
        return getattr(self, "neighbor_backend", "gpumd") == "gpumd" and self._configure_device_cell is not None

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        if self.neighbor_backend != "pydyn":
            raise ValueError("Select neighbor_backend='pydyn' and rebuild before sharing NEP neighbors")
        return NeighborRequest(self.neighbor_cutoff, "full")

    def cache_parameter_key(self):
        return (self.model_file, id(self._lib), tuple(self.symbols), self.neighbor_backend,
                neighbor_parameter_key(self.neighbor_list))

    def _compute_external(self, state):
        if self.neighbor_list is None:
            from pydyn.neighbors import VerletCudaNeighborList
            self.neighbor_list = VerletCudaNeighborList(state.N, 128, self.neighbor_cutoff, skin=0.3)
            self._auto_neighbor_list = self.neighbor_list
        if (getattr(self.neighbor_list, "list_type", "full") != "full"
                or float(getattr(self.neighbor_list, "cutoff", 0)) < self.neighbor_cutoff):
            raise ValueError("NEP requires a full image-aware list covering neighbor_cutoff")
        if self._external_numbers is None or not exact_equal(self._external_numbers, state.atomic_number):
            numbers = cp.asnumpy(state.atomic_number)
            elements = np.asarray([atomic_numbers[s] for s in self.symbols])
            if numbers.shape != (state.N,) or not np.isin(numbers, elements).all():
                raise ValueError("State contains elements absent from the NEP model")
            order = np.argsort(elements)
            types = np.ascontiguousarray(order[np.searchsorted(elements[order], numbers)], dtype=np.int32)
            self._check(self._lib.pydyn_nep_configure_types(self._engine.ptr, types.ctypes.data))
            self._external_numbers = state.atomic_number.copy()
            self.type_mapping_count += 1
            self.configuration_count += 1
        from pydyn.neighbors.shared import NeighborView
        from pydyn.neighbors import VerletCudaNeighborList
        if self._candidates is not None and type(self.neighbor_list) in (NeighborView, VerletCudaNeighborList):
            if type(self.neighbor_list) is NeighborView:
                j, rows, images, capacity, cell = self.neighbor_list.find_candidate_csr(state)
            else:
                _, cell = self.neighbor_list.prepare_candidates(state)
                j, rows, images, capacity = self.neighbor_list.candidate_csr()
            self._check(self._candidates(self._engine.ptr, state.r.data.ptr, j.data.ptr,
                                        rows.data.ptr, images.data.ptr, cell.data.ptr, capacity))
            return
        if type(self.neighbor_list) is NeighborView:
            # Built-in service validates geometry and owns canonical int32 edges.
            # One query obtains CSR directly, without a second snapshot comparison
            # or repeated bounds scan of arrays constructed by the service itself.
            j, rows, offsets, capacity = self.neighbor_list.find_csr(state)
        else:
            j, rows, offsets, capacity = self._external_csr(state)
        self._check(self._external(self._engine.ptr, state.r.data.ptr, j.data.ptr,
                                   rows.data.ptr, offsets.data.ptr, capacity))

    def _external_csr(self, state):
        """Validate arbitrary neighbor providers before passing pointers to CUDA."""
        i, j, offsets = self.neighbor_list.find_neighbor(state)
        if (any(not isinstance(a, cp.ndarray) or a.device.id != state.r.device.id
                for a in (i, j, offsets)) or i.dtype != cp.int32 or j.dtype != cp.int32):
            raise ValueError("NEP requires int32 CuPy neighbor indices on the coordinate device")
        if i.shape != j.shape or i.ndim != 1 or offsets.shape != (i.size, 3):
            raise ValueError("Malformed external neighbor arrays")
        # Stable ordering also makes force accumulation repeatable across rebuilds.
        if not getattr(self.neighbor_list, "csr_ordered", False):
            order = cp.lexsort(cp.stack((offsets[:,2], offsets[:,1], offsets[:,0], j, i)))
            i, j, offsets = i[order], j[order], offsets[order]
        i = cp.ascontiguousarray(i, dtype=cp.int32)
        j = cp.ascontiguousarray(j, dtype=cp.int32)
        offsets = cp.ascontiguousarray(offsets, dtype=cp.float64)
        if i.size and bool(cp.any((i<0)|(i>=state.N)|(j<0)|(j>=state.N))):
            raise ValueError("External neighbor indices out of range")
        # CuPy bincount reduces its input even when minlength is specified.
        # An empty graph still has N+1 zero row offsets and legal capacity one.
        if not i.size:
            return j, cp.zeros(state.N + 1, dtype=cp.int64), offsets, 1
        counts = cp.bincount(i, minlength=state.N)
        capacity = max(1, int(counts.max()))
        rows = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.cumsum(counts, dtype=cp.int64)))
        return j, rows, offsets, capacity

    def invalidate_results(self):
        """External mutation invalidates results and the static metadata binding."""
        super().invalidate_results()
        self._bound_state = None

    def _check(self, status):
        if status:
            raise RuntimeError(self._lib.pydyn_nep_error().decode())

    def _configure(self, state):
        # Independent, exact metadata snapshots survive result invalidation.
        # Equality reduces on device; unchanged species never travel to CPU.
        old = self._metadata
        same_types = (old is not None and old[3] == tuple(self.symbols)
                      and exact_equal(old[0], state.atomic_number))
        same_box = old is not None and exact_equal(old[1], state.box)
        same_pbc = old is not None and exact_equal(old[2], state.pbc)
        if same_types and same_box and same_pbc:
            self._bound_state = state
            return
        if self.uses_device_box:
            if (not isinstance(state.box, cp.ndarray) or state.box.shape != (3, 3)
                    or state.box.dtype != cp.float64 or not state.box.flags.c_contiguous
                    or state.box.device.id != cp.cuda.runtime.getDevice()):
                raise ValueError("NEP device box requires contiguous FP64 (3,3) on the current GPU")
        else:
            cell = np.ascontiguousarray(cp.asnumpy(state.box), dtype=np.float64)
            if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
                raise ValueError("NEP requires a finite right-handed nonsingular (3,3) cell")
        pbc = (self._pbc_host if same_pbc else
               np.ascontiguousarray(cp.asnumpy(state.pbc), dtype=np.int32))
        if pbc.shape != (3,) or not np.isin(pbc, (0, 1)).all():
            raise ValueError("pbc must contain three booleans")
        if same_types:
            types = self._types_host
        else:
            numbers = cp.asnumpy(state.atomic_number)
            elements = np.asarray([atomic_numbers[s] for s in self.symbols])
            if numbers.shape != (state.N,) or not np.isin(numbers, elements).all():
                raise ValueError("State contains elements absent from the NEP model")
            order = np.argsort(elements)
            types = np.ascontiguousarray(order[np.searchsorted(elements[order], numbers)], dtype=np.int32)
        if self.uses_device_box:
            self._check(self._configure_device_cell(self._engine.ptr, state.box.data.ptr,
                                                    pbc.ctypes.data, None if same_types else types.ctypes.data))
        elif same_types and self._configure_cell is not None:
            self._check(self._configure_cell(self._engine.ptr, cell.ctypes.data, pbc.ctypes.data))
        else:
            self._check(self._lib.pydyn_nep_configure(self._engine.ptr, cell.ctypes.data,
                                                    pbc.ctypes.data, types.ctypes.data))
        self._metadata = (state.atomic_number.copy() if not same_types else old[0],
                          state.box.copy(), state.pbc.copy(), tuple(self.symbols))
        self._types_host = types
        self._pbc_host = pbc
        self.type_mapping_count += int(not same_types)
        self.configuration_count += 1
        self._bound_state = state

    def compute(self, state, context=None, properties=None):
        self._compute(state, properties, fresh=False)

    def compute_fresh(self, state, context=None, properties=None):
        self._compute(state, properties, fresh=True)

    def _compute(self, state, properties, *, fresh):
        try:
            self._evaluate(state, properties, fresh=fresh)
        except BaseException:
            self.invalidate_results()
            # A failed device update may already have changed native storage.
            self._metadata = None
            self._external_numbers = None
            raise

    def _evaluate(self, state, properties, *, fresh):
        properties = self.resolve_properties(properties)
        if set(properties) - set(self.implemented_properties):
            raise ValueError("Unsupported NEP property request")
        if cp.cuda.get_current_stream().ptr != 0:
            raise ValueError("NEP requires CuPy's legacy default stream")
        if (not isinstance(state.r, cp.ndarray) or state.r.shape != (state.N, 3)
                or state.r.dtype != cp.float64 or not state.r.flags.c_contiguous or state.N < 1):
            raise ValueError("NEP requires nonempty contiguous FP64 CuPy coordinates (N,3)")
        device = state.r.device.id
        if cp.cuda.runtime.getDevice() != device:
            raise ValueError("Current CUDA device must match state.r")
        if (not fresh and self.cache_matches(state, None)
                and all(prop in self.results for prop in properties)):
            return
        self.state, self.results = None, {}
        key = (state.N, device)
        if self._engine is None or self._key != key:
            self._engine = self._new_engine(state.N, device)
            self._key = key
            self._energy = self._engine.array(0, (state.N,))
            self._forces = self._engine.array(1, (3, state.N)).T
            self._virial = self._engine.array(2, (9, state.N))
            self._bound_state = None
            self._metadata = None
            self._external_numbers = None
        if self.neighbor_backend == "pydyn":
            self._compute_external(state)
        else:
            if not (fresh and self.fixed_cell and self._bound_state is state):
                self._configure(state)
            self._check(self._lib.pydyn_nep_compute(self._engine.ptr, state.r.data.ptr))
        self.evaluation_count += 1
        publish = not fresh or self.publish_fresh_cache
        if publish:
            # GPUMD computes all three in one call, regardless of the request.
            # Keep the complete packet for subsequent force/virial/energy reads.
            properties = self.implemented_properties
        if FORCES in properties:
            self.results[FORCES] = self._forces
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = self._energy.sum()
        if VIRIAL in properties:
            # GPUMD: xx yy zz xy xz yz yx zx zy; PyDyn: full Cartesian tensor.
            v = self._virial.sum(axis=1)
            self.results[VIRIAL] = v[cp.asarray([0, 3, 4, 6, 1, 5, 7, 8, 2])].reshape(3, 3)
        if publish:
            self.state = InputSnapshot(state, None, self.cache_state_fields,
                                       self.cache_context_fields, self.cache_parameter_key())


# Private native-loop selection must never bypass overridden provider methods.
_RESIDENT_ORIGINALS = {name: getattr(NEPForceModel, name, None) for name in
    ('compute', 'compute_fresh', '_compute', '_evaluate', '_compute_external',
     '_external_csr', '_check', 'neighbor_request', 'cache_parameter_key',
     'cache_matches', 'resolve_properties', 'invalidate_results', 'begin_batch', 'end_batch')}
