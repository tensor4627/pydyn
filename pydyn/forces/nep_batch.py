"""One native NEP engine for disconnected, fixed-cell trajectories."""
from __future__ import annotations

from types import SimpleNamespace
import ctypes as ct

import cupy as cp
import numpy as np

from .base import ForceModel
from .cache import GEOMETRY_FIELDS, InputSnapshot, exact_equal, neighbor_parameter_key
from .nep_force import NEPForceModel
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class _DisconnectedNeighbors:
    list_type = "full"
    csr_ordered = True  # concatenation retains each built-in list's ordered centers

    def __init__(self, batch):
        self.batch = batch
        self.cutoff = batch._model.neighbor_cutoff

    def find_neighbor(self, state):
        from pydyn.neighbors import VerletCudaNeighborList
        from pydyn.neighbors.shared import NeighborView

        centers, neighbors, offsets = [], [], []
        for model, start in zip(self.batch.models, self.batch._starts):
            source = model.neighbor_list
            # Only full built-in lists have an established image/geometry contract.
            if type(source) not in (VerletCudaNeighborList, NeighborView):
                raise TypeError("NEPBatch requires built-in full neighbor lists")
            if source.list_type != "full":
                raise ValueError("NEPBatch requires full directed neighbor lists")
            if source.cutoff < model.neighbor_cutoff:
                raise ValueError("Replica neighbors must cover the physical NEP cutoff")
            i, j, image_offsets = source.find_neighbor(model.bound_state)
            count = model.bound_state.N
            if (any(not isinstance(a, cp.ndarray) or a.device.id != self.batch.device
                    for a in (i, j, image_offsets)) or i.dtype != cp.int32 or j.dtype != cp.int32
                    or i.ndim != 1 or j.shape != i.shape or image_offsets.shape != (i.size, 3)
                    or image_offsets.dtype != cp.float64):
                raise ValueError("Malformed replica neighbor graph")
            if bool(cp.any((i < 0) | (i >= count) | (j < 0) | (j >= count))):
                raise ValueError("Replica neighbor indices must stay inside their trajectory")
            if not bool(cp.isfinite(image_offsets).all()):
                raise ValueError("Replica image offsets must be finite")
            centers.append(i + np.int32(start))
            neighbors.append(j + np.int32(start))
            offsets.append(image_offsets)
        # The ordinary external-NEP boundary still validates and sorts this graph.
        return cp.concatenate(centers), cp.concatenate(neighbors), cp.concatenate(offsets)


class _ReplicaNEP(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    geometry_only = True
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()

    def __init__(self, batch, state, neighbors):
        super().__init__()
        self.batch = batch
        self.bound_state = state
        self.neighbor_list = neighbors
        self.cutoff = batch._model.cutoff
        self.neighbor_cutoff = batch._model.neighbor_cutoff

    def checkpoint_identity(self):
        from .checkpoint import neighbor_identity
        return {"artifact_sha256": self.batch._model._checkpoint_model_sha256,
                "neighbors": neighbor_identity(self.neighbor_list),
                "fixed_cell": cp.asnumpy(self.bound_state.box)}

    def neighbor_request(self):
        return self.batch._model.neighbor_request()

    def cache_parameter_key(self):
        return (id(self.batch), neighbor_parameter_key(self.neighbor_list))

    def compute(self, state, context=None, properties=None):
        self.batch._check_execution()
        if state is not self.bound_state:
            raise ValueError("A batch replica is bound to one State; recreate it for restoration")
        requested = self.resolve_properties(properties)
        if set(requested) - set(self.implemented_properties):
            raise ValueError("Unsupported NEP property request")
        if not self.cache_matches(state, None) or any(p not in self.results for p in requested):
            self.batch.compute()

    def compute_fresh(self, state, context=None, properties=None):
        self.invalidate_results()
        self.compute(state, context, properties)


class NEPBatch:
    """Evaluate independent states with one model and one native workspace.

    ``models[i]`` is an ordinary force provider for ``states[i]``. Cells, PBC,
    atom counts and device are fixed for each trajectory. Different trajectories
    may have different cells and atom counts. Outputs are owned copies.
    Use ParallelSimulation to advance the trajectories in lockstep.
    """

    def __init__(self, model_file, states, *, library=None, skin=0.3):
        from pydyn.neighbors import VerletCudaNeighborList

        self.states = tuple(states)
        if not self.states or len({id(s) for s in self.states}) != len(self.states):
            raise ValueError("NEPBatch needs nonempty, distinct States")
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and nonnegative")
        self.device = cp.cuda.runtime.getDevice()
        self._counts = tuple(s.N for s in self.states)
        if any(type(n) is not int or n < 1 for n in self._counts):
            raise ValueError("Batch atom counts must be positive integers")
        self._starts = tuple(np.cumsum((0, *self._counts[:-1])).tolist())
        self.N = sum(self._counts)
        if self.N > np.iinfo(np.int32).max:
            raise ValueError("Batch atom indices exceed int32")
        self._cells = None
        self._validate_states()
        self._cells = tuple((s.box.copy(), s.pbc.copy()) for s in self.states)
        self._model = NEPForceModel(model_file, library=library, neighbor_backend="pydyn")
        self.models = tuple(_ReplicaNEP(self, s, VerletCudaNeighborList(
            s.N, 128, self._model.neighbor_cutoff, skin=skin)) for s in self.states)
        self._model.neighbor_list = _DisconnectedNeighbors(self)
        self._batch_candidates = getattr(self._model._lib, 'pydyn_nep_compute_batch_candidates', None)
        if self._batch_candidates is not None:
            version = getattr(self._model._lib, 'pydyn_nep_batch_candidates_abi_version', None)
            if version is None:
                raise ValueError('NEP batch candidate ABI version is missing')
            version.argtypes, version.restype = [], ct.c_int
            if version() != 1:
                raise ValueError('Unsupported NEP batch candidate ABI')
            self._batch_candidates.argtypes = [ct.c_void_p] * 7 + [ct.c_int]
            self._batch_candidates.restype = ct.c_int
        self._row_replicas = cp.asarray(np.repeat(np.arange(len(self.states), dtype=np.int32), self._counts))
        self._topology_key = None
        self._candidate_refs = ()
        self.backend = 'filtered'
        self.evaluation_count = 0
        self._evaluating = False

    def rebind(self, states):
        """Bind replacement States after checkpoint loading into fresh objects.

        Only a batch that has never evaluated may be rebound. Replica counts
        and atom counts stay fixed; no engine, history or packet is restored.
        """
        if self.evaluation_count or self._model._engine is not None:
            raise RuntimeError("Rebinding requires a fresh unevaluated NEPBatch")
        states = tuple(states)
        if (len(states) != len(self.states) or len({id(s) for s in states}) != len(states)
                or tuple(s.N for s in states) != self._counts):
            raise ValueError("Replacement States must retain replica and atom counts")
        previous, cells = self.states, self._cells
        self.states, self._cells = states, None
        try:
            self._validate_states()
            fresh_cells = tuple((s.box.copy(), s.pbc.copy()) for s in states)
        except BaseException:
            self.states, self._cells = previous, cells
            raise
        self._cells = fresh_cells
        for model, state in zip(self.models, states):
            model.bound_state = state
            model.invalidate_results()
            model.neighbor_list.invalidate()

    def _check_execution(self):
        if cp.cuda.get_current_stream().ptr != 0:
            raise ValueError("NEPBatch requires CuPy's legacy default stream")
        if cp.cuda.runtime.getDevice() != self.device:
            raise ValueError("Current CUDA device must match NEPBatch")

    def _validate_states(self):
        self._check_execution()
        from pydyn.neighbors.shared import NeighborView

        owners = set()
        for model in getattr(self, 'models', ()):
            source = model.neighbor_list
            owner = source.service if type(source) is NeighborView else source
            if id(owner) in owners:
                raise ValueError('Each replica requires a trajectory-local neighbor service')
            owners.add(id(owner))
        for index, (state, count) in enumerate(zip(self.states, self._counts)):
            arrays = ((state.r, (count, 3)), (state.box, (3, 3)),
                      (state.atomic_number, (count,)))
            if state.N != count or any(not isinstance(a, cp.ndarray) or a.shape != shape
                    or a.device.id != self.device for a, shape in arrays):
                raise ValueError("Batch state layout/device/atom count changed")
            if state.r.dtype != cp.float64 or state.box.dtype != cp.float64 or not state.r.flags.c_contiguous:
                raise ValueError("Batch coordinates must be contiguous FP64 and cells must be FP64")
            if (state.atomic_number.dtype.kind not in "iu"
                    or not isinstance(state.pbc, (np.ndarray, cp.ndarray))
                    or state.pbc.shape != (3,) or state.pbc.dtype != np.bool_
                    or isinstance(state.pbc, cp.ndarray) and state.pbc.device.id != self.device):
                raise ValueError("Batch species must be integers and PBC must be boolean")
            if self._cells is None:
                cell = cp.asnumpy(state.box)
                if not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
                    raise ValueError("Batch cells must be finite, right-handed and nonsingular")
            elif not (exact_equal(state.box, self._cells[index][0])
                      and exact_equal(state.pbc, self._cells[index][1])):
                raise ValueError("NEPBatch requires fixed cells and PBC; recreate after changes")

    def invalidate(self):
        for model in self.models:
            model.invalidate_results()
        self._model.invalidate_results()

    @staticmethod
    def _original(obj, definition):
        return all(name not in vars(obj) and vars(type(obj)).get(name) is method
                   for name, method in definition.items())

    def _candidate_graph(self):
        from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList, _BATCH_DEFINITION
        from pydyn.neighbors.shared import NeighborView, SharedNeighborList, _BATCH_DEFINITIONS

        if self._batch_candidates is None:
            return None
        for model in self.models:
            source = model.neighbor_list
            if type(source) is VerletCudaNeighborList:
                if not self._original(source, _BATCH_DEFINITION):
                    return None
            elif type(source) is NeighborView and type(source.service) is SharedNeighborList:
                if (not self._original(source, _BATCH_DEFINITIONS[NeighborView])
                        or not self._original(source.service, _BATCH_DEFINITIONS[SharedNeighborList])):
                    return None
            else:
                return None
            if source.list_type != 'full' or source.cutoff < model.neighbor_cutoff:
                raise ValueError('Replica candidates must be full and cover the NEP cutoff')
        parts, cells, keys = [], [], []
        for model in self.models:
            source = model.neighbor_list
            if type(source) is NeighborView:
                j, rows, images, capacity, cell = source.find_candidate_csr(model.bound_state)
                master = source.service._master
            else:
                _, cell = source.prepare_candidates(model.bound_state)
                j, rows, images, capacity = source.candidate_csr()
                master = source
            if type(master) is not VerletCudaNeighborList or not self._original(master, _BATCH_DEFINITION):
                return None
            parts.append((source, j, rows, images, capacity))
            cells.append(cell)
            keys.append((id(source), id(master), master.rebuild_count,
                         j.data.ptr, rows.data.ptr, images.data.ptr, capacity))
        key = tuple(keys)
        if key != self._topology_key:
            neighbors, rows, images, edge_count = [], [], [], 0
            for start, (_, j, row, image, capacity) in zip(self._starts, parts):
                neighbors.append(j + np.int32(start))
                rows.append(row[:-1] + np.int64(edge_count))
                images.append(image)
                edge_count += j.size
            rows.append(cp.asarray([edge_count], dtype=cp.int64))
            self._graph = (cp.concatenate(neighbors), cp.concatenate(rows), cp.concatenate(images),
                           max(part[4] for part in parts))
            # Keep producers alive, including across rebuilds and allocator reuse.
            self._candidate_refs, self._topology_key = tuple(parts), key
        return self._graph, cp.stack(cells)

    def _compute_candidates(self, combined, graph, cells):
        from ase.data import atomic_numbers

        model = self._model
        if model._engine is None:
            model._engine = model._new_engine(self.N, self.device)
            model._key = (self.N, self.device)
            model._energy = model._engine.array(0, (self.N,))
            model._forces = model._engine.array(1, (3, self.N)).T
            model._virial = model._engine.array(2, (9, self.N))
            model._external_numbers = None
        if model._external_numbers is None or not exact_equal(model._external_numbers, combined.atomic_number):
            numbers = cp.asnumpy(combined.atomic_number)
            elements = np.asarray([atomic_numbers[s] for s in model.symbols])
            if not np.isin(numbers, elements).all():
                raise ValueError('State contains elements absent from the NEP model')
            order = np.argsort(elements)
            types = np.ascontiguousarray(order[np.searchsorted(elements[order], numbers)], dtype=np.int32)
            model._check(model._lib.pydyn_nep_configure_types(model._engine.ptr, types.ctypes.data))
            model._external_numbers = combined.atomic_number.copy()
            model.type_mapping_count += 1
        neighbors, rows, images, capacity = graph
        model._check(self._batch_candidates(model._engine.ptr, combined.r.data.ptr,
            neighbors.data.ptr, rows.data.ptr, images.data.ptr, cells.data.ptr,
            self._row_replicas.data.ptr, capacity))
        model.evaluation_count += 1

    def compute(self):
        """Refresh all physical packets if any replica's exact geometry changed."""
        if self._evaluating:
            raise RuntimeError("NEPBatch is not reentrant")
        self._evaluating = True
        try:
            self._check_execution()
            if all(m.cache_matches(s, None) and len(m.results) == 3
                   for m, s in zip(self.models, self.states)):
                return
            self._validate_states()
            combined = SimpleNamespace(N=self.N, r=cp.concatenate([s.r for s in self.states]),
                atomic_number=cp.concatenate([s.atomic_number for s in self.states]),
                box=self.states[0].box, pbc=self.states[0].pbc)
            candidates = self._candidate_graph()
            if candidates is None:
                self.backend = 'filtered'
                self._model.compute_fresh(combined)
            else:
                self.backend = 'candidates'
                self._compute_candidates(combined, *candidates)
            packets = []
            order = cp.asarray([0, 3, 4, 6, 1, 5, 7, 8, 2])
            for start, count in zip(self._starts, self._counts):
                end = start + count
                packets.append({FORCES: self._model._forces[start:end].copy(),
                    POTENTIAL_ENERGY: self._model._energy[start:end].sum(),
                    VIRIAL: self._model._virial[:, start:end].sum(axis=1)[order].reshape(3, 3)})
            snapshots = [InputSnapshot(s, None, m.cache_state_fields,
                m.cache_context_fields, m.cache_parameter_key()) for m, s in zip(self.models, self.states)]
            for model, packet, snapshot in zip(self.models, packets, snapshots):
                model.results, model.state = packet, snapshot
            self.evaluation_count += 1
        except BaseException:
            self.invalidate()
            self._model._metadata = None
            self._model._external_numbers = None
            raise
        finally:
            self._evaluating = False
