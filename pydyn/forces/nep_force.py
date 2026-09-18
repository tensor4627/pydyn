"""GPUMD native NEP CUDA backend for CuPy-resident PyDyn states."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import weakref

import cupy as cp
import numpy as np
from ase.data import atomic_numbers

from .base import ForceModel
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
    GPUMD uses the legacy default CUDA stream; other streams are rejected.
    """
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    geometry_only = True

    def __init__(self, model_file="nep.txt", *, library=None, fixed_cell=False):
        super().__init__()
        self.model_file = str(Path(model_file).resolve(strict=True))
        header = Path(self.model_file).read_text().splitlines()[0].split()
        if not header or header[0] not in {f"nep{v}{s}" for v in (3, 4, 5) for s in ("", "_zbl")}:
            raise ValueError("Only ordinary NEP3/4/5 and ZBL models are supported")
        self.symbols = header[2:]
        if (int(header[1]) != len(self.symbols) or len(set(self.symbols)) != len(self.symbols)
                or any(s not in atomic_numbers for s in self.symbols)):
            raise ValueError("Invalid NEP element header")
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
        self.fixed_cell = bool(fixed_cell)
        self._engine = None
        self._bound_state = None

    def invalidate_results(self):
        """External mutation invalidates results and the static metadata binding."""
        super().invalidate_results()
        self._bound_state = None

    def _check(self, status):
        if status:
            raise RuntimeError(self._lib.pydyn_nep_error().decode())

    def _configure(self, state):
        cell = np.ascontiguousarray(cp.asnumpy(state.box), dtype=np.float64)
        pbc = np.ascontiguousarray(cp.asnumpy(state.pbc), dtype=np.int32)
        numbers = cp.asnumpy(state.atomic_number)
        if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
            raise ValueError("NEP requires a finite right-handed nonsingular (3,3) cell")
        if pbc.shape != (3,) or not np.isin(pbc, (0, 1)).all():
            raise ValueError("pbc must contain three booleans")
        mapping = {atomic_numbers[s]: i for i, s in enumerate(self.symbols)}
        if numbers.shape != (state.N,) or not np.isin(numbers, list(mapping)).all():
            raise ValueError("State contains elements absent from the NEP model")
        types = np.asarray([mapping[z] for z in numbers], dtype=np.int32)
        self._check(self._lib.pydyn_nep_configure(self._engine.ptr, cell.ctypes.data,
                                                pbc.ctypes.data, types.ctypes.data))
        self._bound_state = state

    def compute(self, state, context=None, properties=None):
        self._compute(state, properties, fresh=False)

    def compute_fresh(self, state, context=None, properties=None):
        self._compute(state, properties, fresh=True)

    def _compute(self, state, properties, *, fresh):
        self.results = {}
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
        key = (state.N, device)
        if self._engine is None or self._key != key:
            self.results = {}
            self._engine = _Engine(self._lib, self.model_file, state.N, device)
            self._key = key
            self._energy = self._engine.array(0, (state.N,))
            self._forces = self._engine.array(1, (3, state.N)).T
            self._virial = self._engine.array(2, (9, state.N))
            self._bound_state = None
        if not (fresh and self.fixed_cell and self._bound_state is state):
            self._configure(state)
        self.results = {}
        self._check(self._lib.pydyn_nep_compute(self._engine.ptr, state.r.data.ptr))
        if FORCES in properties:
            self.results[FORCES] = self._forces
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = self._energy.sum()
        if VIRIAL in properties:
            # GPUMD: xx yy zz xy xz yz yx zx zy; PyDyn: full Cartesian tensor.
            v = self._virial.sum(axis=1)
            self.results[VIRIAL] = v[cp.asarray([0, 3, 4, 6, 1, 5, 7, 8, 2])].reshape(3, 3)
