"""Task-local full candidate graph, with exact-geometry per-consumer views."""
from dataclasses import dataclass
import math

import cupy as cp

from pydyn.forces.cache import GEOMETRY_FIELDS, InputSnapshot
from .verlet_cuda_neighbor import VerletCudaNeighborList


@dataclass(frozen=True)
class NeighborRequest:
    cutoff: float
    list_type: str = "full"

    def __post_init__(self):
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("Neighbor cutoff must be positive and finite")
        if self.list_type not in ("full", "half"):
            raise ValueError("Neighbor list_type must be full or half")


class SharedNeighborList:
    """Collect all cutoffs before execution; one service per trajectory.

    Build at max(cutoffs)+skin, refresh current geometry once, then filter on
    GPU. Views are read-only by contract, retained until geometry changes.
    Different states/PBC/species/atom orders never share cached geometry.
    Components still enforce their own image, capacity and physics contracts.
    """
    def __init__(self, requests, *, skin=0.3, initial_capacity=128):
        if not requests:
            raise ValueError("Declare at least one neighbor request")
        self._requests = {name: (value if isinstance(value, NeighborRequest) else NeighborRequest(float(value)))
                          for name, value in requests.items()}
        self.cutoff = max(request.cutoff for request in self._requests.values())
        self.skin, self.initial_capacity = skin, initial_capacity
        self._master = None
        self._snapshot = None
        self._packets = {}
        self._csr = {}
        self._views = {}
        self.geometry_count = 0

    @classmethod
    def bind(cls, components, **kwargs):
        """Collect explicit requirements and attach views before any execution.

        Components expose neighbor_request() and a neighbor_list attribute.
        Unsupported components fail before any provider is modified. This does
        not change force routing or combine several sampling runtimes.
        """
        requests = {}
        if len({id(c) for c in components.values()}) != len(components):
            raise ValueError("Each component must be registered once")
        for name, component in components.items():
            declaration = getattr(component, "neighbor_request", None)
            if not callable(declaration) or not hasattr(component, "neighbor_list"):
                raise TypeError(f"{name} does not declare an external neighbor contract")
            if getattr(component, "results", None) or getattr(component, "_sim", None) is not None:
                raise ValueError("Bind shared neighbors before component execution")
            requests[name] = declaration()
        service = cls(requests, **kwargs)
        for name, component in components.items():
            component.neighbor_list = service.view(name)
        return service

    @property
    def rebuild_count(self):
        return 0 if self._master is None else self._master.rebuild_count

    def view(self, name):
        if name not in self._views:
            self._views[name] = NeighborView(self, name, self._requests[name])
        return self._views[name]

    def invalidate(self, reason="explicit"):
        self._snapshot = None
        self._packets.clear()
        self._csr.clear()
        if self._master is not None:
            self._master.invalidate(reason)

    def _find(self, state, name):
        if self._snapshot is None or not self._snapshot.matches(state, None, GEOMETRY_FIELDS, (), ()):
            self._snapshot = None
            self._packets.clear()
            self._csr.clear()
            if self._master is None:
                self._master = VerletCudaNeighborList(state.N, self.initial_capacity,
                    self.cutoff, skin=self.skin, list_type="full")
            i, j, offsets = self._master.find_neighbor(state, with_distances=True)
            self._all = i, j, offsets, self._master.last_image_shifts
            self._distance2 = self._master.last_distance2
            self._snapshot = InputSnapshot(state, None, GEOMETRY_FIELDS, (), ())
            self.geometry_count += 1
        request = self._requests[name]
        key = request.cutoff, request.list_type
        if key not in self._packets:
            i, j, offsets, images = self._all
            if request.cutoff == self.cutoff and request.list_type == "full":
                packet = self._all
            else:
                keep = self._distance2 < request.cutoff**2
                if request.list_type == "half":
                    a,b,c = images.T
                    keep &= (i<j) | ((i==j) & ((a>0) | ((a==0)&(b>0)) | ((a==0)&(b==0)&(c>0))))
                # Boolean indexing independently scans the mask for every array.
                # Compact once, then gather all fields with the same indices.
                selected = cp.flatnonzero(keep)
                packet = i[selected], j[selected], offsets[selected], images[selected]
            self._packets[key] = packet
        return self._packets[key]


class NeighborView:
    """find_neighbor-compatible view for NEP, HotPP, or sampling consumers."""
    csr_ordered = True
    def __init__(self, service, name, request):
        self.service, self.name = service, name
        self._request = request
        self.last_image_shifts = None

    @property
    def cutoff(self):
        return self._request.cutoff

    @property
    def list_type(self):
        return self._request.list_type

    def invalidate(self, reason="explicit"):
        self.service.invalidate(reason)

    def find_neighbor(self, state):
        i, j, offsets, self.last_image_shifts = self.service._find(state, self.name)
        return i, j, offsets

    def find_csr(self, state):
        """Read-only (neighbors, row offsets, image offsets, row capacity bound)."""
        i, j, offsets = self.find_neighbor(state)
        key = self.cutoff, self.list_type
        if key not in self.service._csr:
            # Ordered centers permit direct row boundaries without histogram,
            # scan, or per-step scalar download. Filtered rows cannot exceed
            # the maximum already counted when the master graph was rebuilt.
            rows = cp.searchsorted(i, cp.arange(state.N+1, dtype=cp.int32)).astype(cp.int64, copy=False)
            capacity = max(1, self.service._master.candidate_max_neighbors)
            self.service._csr[key] = (j, rows, cp.ascontiguousarray(offsets), capacity)
        return self.service._csr[key]
