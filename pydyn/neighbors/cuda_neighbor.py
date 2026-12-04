"""CUDA neighbor-list wrapper with capacity and cell-safety checks."""

import math
import numbers

import cupy as cp
import numpy as np

from .libneighbor import NeighborList as _CudaNeighborBackend


def _float32_multiply(left, right):
    return np.float32(np.float32(left) * np.float32(right))


def _float32_subtract(left, right):
    return np.float32(np.float32(left) - np.float32(right))


def _float32_add(left, right):
    return np.float32(np.float32(left) + np.float32(right))


def _float32_area(left, right):
    s1 = _float32_subtract(
        _float32_multiply(left[1], right[2]),
        _float32_multiply(left[2], right[1]),
    )
    s2 = _float32_subtract(
        _float32_multiply(left[2], right[0]),
        _float32_multiply(left[0], right[2]),
    )
    s3 = _float32_subtract(
        _float32_multiply(left[0], right[1]),
        _float32_multiply(left[1], right[0]),
    )
    squared = _float32_add(
        _float32_add(
            _float32_multiply(s1, s1),
            _float32_multiply(s2, s2),
        ),
        _float32_multiply(s3, s3),
    )
    return np.float32(np.sqrt(squared))


def _backend_float32_geometry(box):
    """Reproduce the CUDA backend's host-side float geometry arithmetic."""
    h = np.asarray(box, dtype=np.float32).T.reshape(-1)
    minor0 = _float32_subtract(
        _float32_multiply(h[4], h[8]),
        _float32_multiply(h[5], h[7]),
    )
    minor1 = _float32_subtract(
        _float32_multiply(h[5], h[6]),
        _float32_multiply(h[3], h[8]),
    )
    minor2 = _float32_subtract(
        _float32_multiply(h[3], h[7]),
        _float32_multiply(h[4], h[6]),
    )
    determinant = _float32_add(
        _float32_add(
            _float32_multiply(h[0], minor0),
            _float32_multiply(h[1], minor1),
        ),
        _float32_multiply(h[2], minor2),
    )
    a = np.asarray([h[0], h[3], h[6]], dtype=np.float32)
    b = np.asarray([h[1], h[4], h[7]], dtype=np.float32)
    c = np.asarray([h[2], h[5], h[8]], dtype=np.float32)
    areas = np.asarray(
        [
            _float32_area(b, c),
            _float32_area(c, a),
            _float32_area(a, b),
        ],
        dtype=np.float32,
    )
    return determinant, areas


class CudaNeighborList:
    """Find nearest-image neighbor pairs with the CUDA cell-list backend."""

    list_type = "full"

    def __init__(self, N, MN, rc):
        if not isinstance(N, numbers.Integral) or isinstance(N, bool) or N <= 0:
            raise ValueError("N must be a positive integer")
        if not isinstance(MN, numbers.Integral) or isinstance(MN, bool) or MN <= 0:
            raise ValueError("MN must be a positive integer")
        if not isinstance(rc, numbers.Real) or not math.isfinite(rc) or rc <= 0:
            raise ValueError("rc must be a positive finite number")

        self.N = int(N)
        self.rc = float(rc)
        self._allocate(int(MN))

    def _allocate(self, capacity):
        """Allocate the CUDA backend and output buffers for one capacity."""
        self._capacity = capacity
        self.nb = _CudaNeighborBackend(self.N, capacity, self.rc)
        self.idx_i = cp.zeros(self.N * capacity, dtype=cp.int32)
        self.idx_j = cp.zeros(self.N * capacity, dtype=cp.int32)
        self.offset = cp.zeros(self.N * capacity * 3, dtype=cp.float32)
        self.n_neigh = 0

    @property
    def capacity(self):
        """Current per-atom neighbor capacity of the CUDA buffers."""
        return self._capacity

    def _validate_state(self, state):
        """Reject incompatible states and unsupported periodic small cells."""
        if state.N != self.N:
            raise ValueError(
                f"CudaNeighborList atom count is {self.N}, but state.N is {state.N}"
            )

        box32 = cp.asarray(state.box, dtype=cp.float32)
        if box32.shape != (3, 3):
            raise ValueError("state.box must have shape (3, 3)")
        if not bool(cp.all(cp.isfinite(box32))):
            raise ValueError(
                "state.box must remain finite when represented as float32"
            )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            signed_volume, areas = _backend_float32_geometry(cp.asnumpy(box32))
        if not math.isfinite(signed_volume) or signed_volume == 0:
            raise ValueError(
                "state.box must remain non-degenerate when represented as float32"
            )
        if signed_volume < 0:
            raise ValueError("CudaNeighborList requires a right-handed state.box")
        volume = np.float32(signed_volume)
        if (
            not bool(np.all(np.isfinite(areas)))
            or bool(np.any(areas <= 0))
        ):
            raise ValueError(
                "state.box must remain non-degenerate when represented as float32"
            )

        pbc = cp.asnumpy(cp.asarray(state.pbc, dtype=cp.bool_))
        if pbc.shape != (3,):
            raise ValueError("state.pbc must have shape (3,)")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            heights = np.asarray(volume / areas, dtype=np.float32)
        minimum_height = 2.0 * self.rc
        unsafe = [
            (axis, height)
            for axis, periodic, height in zip("xyz", pbc, heights)
            if periodic and height < minimum_height
        ]
        if unsafe:
            details = ", ".join(
                f"{axis}={height:.6g} Angstrom" for axis, height in unsafe
            )
            raise ValueError(
                "CudaNeighborList requires every periodic cell height to be at "
                f"least 2 * rc ({minimum_height:.6g} Angstrom); got {details}. "
                "Use SmallCellNeighborList for this periodic small cell."
            )
        return box32

    def _search_once(self, state, box):
        """Run one CUDA search with the currently allocated capacity."""
        h = box.transpose(1, 0).reshape(-1).tolist()
        self.nb.update_box(h, state.pbc[0], state.pbc[1], state.pbc[2])
        x = state.r[:, 0].astype(cp.float32)
        y = state.r[:, 1].astype(cp.float32)
        z = state.r[:, 2].astype(cp.float32)
        # libneighbor launches on CUDA's legacy default stream. It must wait
        # for coordinates produced on a nonblocking CuPy stream.
        stream = cp.cuda.get_current_stream()
        if stream.ptr != cp.cuda.Stream.null.ptr:
            cp.cuda.Stream.null.wait_event(stream.record())
        return self.nb.find_neighbor(
            x.data.ptr,
            y.data.ptr,
            z.data.ptr,
        )

    def find_neighbor(self, state):
        """Return complete directed neighbor pairs and periodic offsets."""
        box = self._validate_state(state)
        while True:
            n_neigh = self._search_once(state, box)
            required = int(self.nb.required_capacity)
            if required <= self.capacity:
                break
            self._allocate(required)

        self.nb.convert_ijS(
            self.idx_i.data.ptr, self.idx_j.data.ptr, self.offset.data.ptr
        )
        # The conversion kernel also runs on the legacy default stream. Make
        # its borrowed output buffers visible before the caller consumes them.
        stream = cp.cuda.get_current_stream()
        if stream.ptr != cp.cuda.Stream.null.ptr:
            stream.wait_event(cp.cuda.Stream.null.record())
        self.n_neigh = n_neigh
        return (
            self.idx_i[:n_neigh],
            self.idx_j[:n_neigh],
            self.offset[: 3 * n_neigh].reshape(-1, 3),
        )
