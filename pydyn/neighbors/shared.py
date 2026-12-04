"""Task-local full candidate graph, with exact-geometry per-consumer views."""
from dataclasses import dataclass
import math
import numbers

import cupy as cp
import numpy as np

from pydyn.forces.cache import GEOMETRY_FIELDS, InputSnapshot
from .verlet_cuda_neighbor import VerletCudaNeighborList


# Keep distance arithmetic identical to _image_kernels.image_geometry, including
# disabled FMA contraction. Candidate topology is sorted only at rebuild.
_pair_candidates = cp.ElementwiseKernel(
    'raw float64 r, raw float64 h, raw float64 inv, raw int32 src, raw int32 dst, '
    'raw int64 images, float64 cutoff2',
    'bool active, bool bad_image',
    r'''
    long long a = images[3*i], b = images[3*i+1], c = images[3*i+2];
    double sx = (a*h[0] + b*h[3]) + c*h[6];
    double sy = (a*h[1] + b*h[4]) + c*h[7];
    double sz = (a*h[2] + b*h[5]) + c*h[8];
    double x = r[3*dst[i]] - r[3*src[i]];
    double y = r[3*dst[i]+1] - r[3*src[i]+1];
    double z = r[3*dst[i]+2] - r[3*src[i]+2];
    double dx = x + sx, dy = y + sy, dz = z + sz;
    active = ((dx*dx + dy*dy) + dz*dz) < cutoff2;
    bad_image = false;
    if (active) {
        for (int k=0; k<3; ++k) {
            double f = (x*inv[k] + y*inv[3+k]) + z*inv[6+k];
            bad_image |= images[3*i+k] != -nearbyint(f);
        }
    }
    ''', 'pydyn_pair_candidates', options=('--fmad=false',))

_pack_pairs = cp.ElementwiseKernel(
    'raw int64 selected, raw int32 src, raw int32 dst, raw bool bad_image, int64 capacity',
    'raw int64 pairs, bool invalid',
    r'''
    long long edge = selected[i];
    pairs[2*i] = src[edge]; pairs[2*i+1] = dst[edge];
    invalid = bad_image[edge]
           || (i > 0 && src[edge] == src[selected[i-1]] && dst[edge] == dst[selected[i-1]])
           || (i >= capacity && src[edge] == src[selected[i-capacity]]);
    ''', 'pydyn_pack_minimum_pairs', options=('--fmad=false',))


@dataclass(frozen=True)
class NeighborRequest:
    cutoff: float
    list_type: str = "full"
    image_mode: str = "explicit"
    max_neighbors: int | None = None

    def __post_init__(self):
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("Neighbor cutoff must be positive and finite")
        if self.list_type not in ("full", "half"):
            raise ValueError("Neighbor list_type must be full or half")
        if self.image_mode not in ('explicit', 'minimum'):
            raise ValueError('image_mode must be explicit or minimum')
        if self.max_neighbors is not None and (isinstance(self.max_neighbors, bool)
                or not isinstance(self.max_neighbors, numbers.Integral) or self.max_neighbors < 1):
            raise ValueError('max_neighbors must be a positive integer')
        if self.image_mode == 'minimum' and (self.list_type != 'full' or self.max_neighbors is None):
            raise ValueError('minimum-image pairs require a full list and max_neighbors')


class SharedNeighborList:
    """Collect all cutoffs before execution; one service per trajectory.

    Build at max(cutoffs)+skin, refresh current geometry once, then filter on
    GPU. Views are read-only by contract, retained until geometry changes.
    Different states/PBC/species/atom orders never share cached geometry.
    Components still enforce their own image, capacity and physics contracts.
    """
    def __init__(self, requests, *, skin=0.3, initial_capacity=128, cell_policy="lammps"):
        if not requests:
            raise ValueError("Declare at least one neighbor request")
        if cell_policy not in ("lammps", "deformation", "rebuild"):
            raise ValueError("cell_policy must be 'lammps', 'deformation' or 'rebuild'")
        self._requests = {name: (value if isinstance(value, NeighborRequest) else NeighborRequest(float(value)))
                          for name, value in requests.items()}
        self.cutoff = max(request.cutoff for request in self._requests.values())
        self.skin, self.initial_capacity = skin, initial_capacity
        self.cell_policy = cell_policy
        self._master = None
        self._snapshot = None
        self._all = None
        self._packets = {}
        self._csr = {}
        self._pairs = {}
        self._pair_cells = {}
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
        self._pairs.clear()
        self._pair_cells.clear()
        if self._master is not None:
            self._master.invalidate(reason)

    def _prepare(self, state):
        if self._snapshot is None or not self._snapshot.matches(state, None, GEOMETRY_FIELDS, (), ()):
            self._snapshot = None
            self._all = None
            self._packets.clear()
            self._csr.clear()
            self._pairs.clear()
            if self._master is None:
                self._master = VerletCudaNeighborList(state.N, self.initial_capacity,
                    self.cutoff, skin=self.skin, list_type="full", cell_policy=self.cell_policy)
            self._master.prepare_candidates(state)
            self._snapshot = InputSnapshot(state, None, GEOMETRY_FIELDS, (), ())
            # A numeric cache hit can come from another State, or from a
            # replacement array. Never retain writable arrays from the caller.
            owned = self._snapshot.values[0]
            self._current_r = cp.ascontiguousarray(owned['r'], dtype=cp.float64)
            self._current_h = cp.ascontiguousarray(owned['box'], dtype=cp.float64)
            self.geometry_count += 1

    def _find(self, state, name):
        self._prepare(state)
        if self._all is None:
            i, j, offsets = self._master._filter_candidates(
                self._current_r, self._current_h, self.cutoff, "full", True)
            self._all = i, j, offsets, self._master.last_image_shifts
            self._distance2 = self._master.last_distance2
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

    def find_candidate_csr(self, state):
        """Borrow unfiltered master CSR, integer images and the current GPU cell.

        Consumers must apply their own physical cutoffs. The graph can include
        other requests' larger cutoffs as well as the Verlet skin.
        """
        if self.list_type != "full":
            raise ValueError("Candidate CSR requires a full-list request")
        self.service._prepare(state)
        return (*self.service._master.candidate_csr(), self.service._current_h)

    def find_minimum_pairs(self, state):
        return self._minimum_pairs(state)

    def find_masked_pairs(self, state):
        """Borrow fixed-capacity pairs, validity mask and device scalar count."""
        return self._minimum_pairs(state, masked=True)

    def _minimum_pairs(self, state, *, masked=False):
        """Borrow sorted int64 pairs after current-cell/image/capacity checks.

        Consumers may trust this exact built-in view, not arbitrary objects
        implementing a similarly named method. Exact snapshots still detect
        unannounced in-place geometry edits before reusing checked packets.
        """
        request = self._request
        if request.image_mode != 'minimum':
            raise ValueError('Declare a minimum-image request before execution')
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError('Minimum-image pairs require FP64 geometry')
        self.service._prepare(state)
        key = (request, "masked_pairs_v1") if masked else request
        if key in self.service._pairs:
            return self.service._pairs[key]
        master = self.service._master
        box, pbc = master.validated_box, master.validated_pbc
        if not pbc.all():
            raise ValueError('Minimum-image pairs require full three-dimensional PBC')
        cell = self.service._pair_cells.get(request)
        if cell is None or not np.array_equal(cell[0], box):
            volume = np.linalg.det(box)
            areas = np.linalg.norm(np.cross(box[[1,2,0]], box[[2,0,1]]), axis=1)
            if np.any(volume / areas <= 2 * request.cutoff):
                raise ValueError('Cell heights must be > 2 * neighbor_rc')
            cell = (box.copy(), cp.asarray(np.linalg.inv(box)))
            self.service._pair_cells[request] = cell
        # Borrow candidate topology directly. Ordinary filtered views stay lazy;
        # no Cartesian image-offset arrays or per-step edge sort are needed.
        i, j, images = master._idx_i, master._idx_j, master._images
        r, h = self.service._current_r, self.service._current_h
        from ._pair_rows import minimum_pairs
        pairs = minimum_pairs(r, h, cell[1], i, j, images,
                              master._candidate_rows, request.cutoff**2,
                              request.max_neighbors, masked=masked)
        if pairs is not None:
            self.service._pairs[key] = pairs
            return pairs
        if masked:
            raise ValueError("Masked pairs require canonical contiguous candidate CSR")
        # Unsupported storage or missing canonical CSR rows retain mask compaction.
        active, bad_image = _pair_candidates(r, h, cell[1], i, j, images,
                                             request.cutoff**2, size=i.size)
        selected = cp.flatnonzero(active)
        pairs = cp.empty((selected.size, 2), dtype=cp.int64)
        if selected.size:
            invalid = cp.empty(selected.size, dtype=bool)
            _pack_pairs(selected, i, j, bad_image, request.max_neighbors, pairs, invalid)
            if bool(invalid.any()):
                raise ValueError('Neighbor images, duplicates or capacity violate the minimum-image contract')
        self.service._pairs[request] = pairs
        return pairs


_BATCH_DEFINITIONS = {cls: {name: value for name, value in vars(cls).items()
                           if callable(value) or isinstance(value, property)}
                      for cls in (SharedNeighborList, NeighborView)}
