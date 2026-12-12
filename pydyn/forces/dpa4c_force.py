"""GPU-resident DeepMD pt_expt graph-lower force provider.

This is an optional, version-scoped integration, not a generic DeepMD/ASE
calculator. Geometry crosses CuPy/Torch via DLPack; DeepMD owns its carry-all
periodic graph and AOTI execution. No MD or sampling state lives in this class.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
import json
import math
from pathlib import Path
import zipfile

import cupy as cp
import numpy as np
import torch
from ase.data import atomic_numbers

from ..plugins import ForcePlugin
from .ml import cupy_to_torch, torch_to_cupy, require_torch_cuda
from .properties import POTENTIAL_ENERGY, FORCES, VIRIAL
from .cache import GEOMETRY_FIELDS, InputSnapshot


def read_dpa4c_metadata(model_file):
    """Read and validate the supported ABI before loading executable code."""
    path = Path(model_file)
    if path.suffix != ".pt2":
        raise ValueError("DPA4C requires a trusted DeepMD frozen/compressed .pt2 archive")
    with zipfile.ZipFile(path) as archive:
        try:
            metadata = json.loads(archive.read("model/extra/metadata.json"))
        except KeyError as exc:
            raise ValueError("Not a DeepMD pt_expt .pt2 archive (not a pyGAS bundle)") from exc
    if metadata.get("lower_input_kind") not in ("graph", "dpa4c_canonical"):
        raise ValueError("Supported DeepMD lowers: graph and dpa4c_canonical only")
    if metadata.get("is_spin") or metadata.get("has_message_passing"):
        raise ValueError("Spin and message-passing models are not supported")
    if any(metadata.get(key, 0) for key in ("dim_fparam", "dim_aparam", "dim_chg_spin")) or metadata.get("has_chg_spin_ebd"):
        raise ValueError("Conditioned models need a separate explicit input contract")
    cutoff = float(metadata.get("rcut", 0))
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Model cutoff must be finite and positive")
    types = metadata.get("type_map", [])
    if not types or len(set(types)) != len(types) or any(t not in atomic_numbers for t in types):
        raise ValueError("type_map must contain unique chemical element names")
    if not {"energy", "force", "virial"}.issubset(metadata.get("output_keys", [])):
        raise ValueError("Model must export total energy, force and total virial")
    if metadata.get("graph_edge_dtype") not in ("float32", "float64"):
        raise ValueError("Explicit graph_edge_dtype float32/float64 is required")
    return metadata


class DPA4CForceModel(ForcePlugin):
    """Optional DPA4C physical force plugin, registerable as ``dpa4c``.

    Tested stack: DeepMD 3.2.1.dev0+g8cfd46e37.d20260901, Torch 2.11/cu128.
    ``model_file`` must be trusted: AOTI archives contain executable code.
    ``expected_sha256`` additionally pins a deployment artifact. Use a separate
    instance per simulation. Partial PBC, spin and external conditioning fail
    explicitly. Full PBC and isolated nonperiodic systems use DeepMD's own GPU
    neighbor builder; there is no N x N fallback or CPU geometry round trip.
    """
    name = "dpa4c"
    version = "1.1"
    description = "DeepMD DPA4C GPU graph/AOTI physical potential"
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    geometry_only = True
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()
    publish_fresh_cache = False

    def __init__(
        self,
        model_file,
        *,
        expected_sha256=None,
        reproducibility="tolerance",
        neighbor_skin=0.0,
        publish_fresh_cache=False,
    ):
        super().__init__()
        if reproducibility not in ("tolerance", "bitwise"):
            raise ValueError("reproducibility must be 'tolerance' or 'bitwise'")
        neighbor_skin = float(neighbor_skin)
        if not math.isfinite(neighbor_skin) or neighbor_skin < 0:
            raise ValueError("neighbor_skin must be finite and nonnegative")
        require_torch_cuda()
        if torch.__version__.split("+")[0] != "2.11.0" or torch.version.cuda != "12.8":
            raise RuntimeError(
                "This DPA4C adapter requires Torch 2.11.0 with CUDA 12.8"
            )
        self.model_file = str(Path(model_file).resolve())
        self.metadata = read_dpa4c_metadata(self.model_file)
        with open(self.model_file, "rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        self.sha256 = digest.hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256.lower():
            raise ValueError("DPA4C model SHA-256 mismatch")
        try:
            import deepmd
            from deepmd.infer import DeepPot
            from deepmd.pt_expt.utils.env import DEVICE
            from deepmd.pt_expt.utils.nv_graph_builder import build_neighbor_graph_nv
            from deepmd.pt.utils.nv_nlist import is_nv_available
            from deepmd.pt_expt.utils.canonical_graph import CanonicalGraph
            from deepmd.dpmodel.utils.neighbor_graph import attach_edge_csr
        except ImportError as exc:
            raise ImportError(
                "DPA4C requires DeepMD pt_expt and "
                "nvalchemi-toolkit-ops with GPU neighbor support"
            ) from exc
        self.device = torch.device(DEVICE)
        if self.device.type != "cuda" or self.device.index not in (None, torch.cuda.current_device()):
            raise ValueError("DeepMD and Torch must use the same current CUDA device")
        if not is_nv_available():
            raise ImportError("DPA4C requires nvalchemi-toolkit-ops GPU neighbors; no CPU fallback")
        self.reference = DeepPot(self.model_file, auto_batch_size=False, neighbor_graph_method="nv")
        self._backend = self.reference.deep_eval
        if not callable(getattr(self._backend, "_pt2_runner", None)):
            raise RuntimeError("Incompatible DeepMD pt_expt loader API")
        self._build_graph = build_neighbor_graph_nv
        self._canonical_graph_type = CanonicalGraph
        self._attach_csr = attach_edge_csr
        self._pair_excl = self._backend._model_pair_excl()
        self.cutoff = float(self.metadata["rcut"])
        self.edge_dtype = getattr(torch, self.metadata["graph_edge_dtype"])
        self.reproducibility = reproducibility
        self.neighbor_skin = neighbor_skin
        self.publish_fresh_cache = bool(publish_fresh_cache)
        lookup = torch.full((119,), -1, dtype=torch.int64, device=self.device)
        for index, symbol in enumerate(self.metadata["type_map"]):
            lookup[atomic_numbers[symbol]] = index
        self._type_lookup = lookup
        self.evaluation_count = 0
        self._last_edge_count = 0
        self.graph_rebuild_count = 0
        self.graph_reuse_count = 0
        self.topology_rebuild_count = 0
        self.topology_reuse_count = 0
        self._neighbor_cache = None
        self._fast_arrays = None
        self._fast_pbc_object = None
        self._fast_pbc = None
        self._fast_coords = None
        self._fast_box = None
        self._fast_types = None
        self._batch_active = False
        self._pending_finite = None
        self._deterministic = torch.are_deterministic_algorithms_enabled()
        self.physical_id = (f"dpa4c:{self.sha256}:adapter-v4:reproducibility={reproducibility}:"
                            f"skin={neighbor_skin:.17g}:deepmd={deepmd.__version__}:"
                            f"torch={torch.__version__}:edge={self.metadata['graph_edge_dtype']}:nv:"
                            f"deterministic={torch.are_deterministic_algorithms_enabled()}")

    @property
    def last_edge_count(self):
        """Return the physical edge count, synchronizing only on inspection."""
        if isinstance(self._last_edge_count, torch.Tensor):
            return int(self._last_edge_count.item())
        return int(self._last_edge_count)

    @staticmethod
    def _attach_destination_sorted_csr(graph, n_nodes, source_order=None):
        """Build dual CSR for a destination-major graph without sorting it again.

        ``build_neighbor_graph_nv`` decodes its dense neighbor matrix in center
        row order.  Pair-exclusion compaction and the optional lexicographic
        ordering below preserve that order.  Padding is an inactive suffix.
        Consequently only the source permutation needs an argsort here.
        """
        edge_index = graph.edge_index
        edge_mask = graph.edge_mask
        edge_count = edge_index.shape[1]
        device = edge_index.device
        order_dtype = edge_index.dtype

        destination_key = torch.where(edge_mask, edge_index[1], n_nodes)
        source_key = torch.where(edge_mask, edge_index[0], n_nodes)

        destination_counts = torch.bincount(
            destination_key, minlength=n_nodes + 1
        )[:n_nodes]
        destination_row_ptr = torch.zeros(
            n_nodes + 1, dtype=torch.int64, device=device
        )
        torch.cumsum(destination_counts, dim=0, out=destination_row_ptr[1:])

        if source_order is None:
            source_order = torch.argsort(source_key, stable=True)
        source_counts = torch.bincount(source_key, minlength=n_nodes + 1)[:n_nodes]
        source_row_ptr = torch.zeros(
            n_nodes + 1, dtype=torch.int64, device=device
        )
        torch.cumsum(source_counts, dim=0, out=source_row_ptr[1:])

        return replace(
            graph,
            destination_order=torch.arange(
                edge_count, dtype=order_dtype, device=device
            ),
            destination_row_ptr=destination_row_ptr,
            source_order=source_order.to(order_dtype),
            source_row_ptr=source_row_ptr,
            destination_sorted=True,
        )

    def _order_graph(self, graph, n_nodes):
        """Apply the selected physical-edge reduction order once per rebuild."""
        if self.reproducibility != "bitwise":
            return graph
        # GPU cell insertion is not deterministic. A total order fixes FP32
        # reduction order, including multiple periodic images of one atom pair.
        # The masked destination key keeps guards last.
        order = torch.arange(graph.edge_index.shape[1], device=self.device)
        for key in (
            graph.edge_vec[:, 2],
            graph.edge_vec[:, 1],
            graph.edge_vec[:, 0],
            graph.edge_index[0],
        ):
            order = order[torch.argsort(key[order], stable=True)]
        destination = torch.where(graph.edge_mask, graph.edge_index[1], n_nodes)
        order = order[torch.argsort(destination[order], stable=True)]
        return replace(
            graph,
            edge_index=graph.edge_index[:, order].contiguous(),
            edge_vec=graph.edge_vec[order].contiguous(),
            edge_mask=graph.edge_mask[order].contiguous(),
        )

    def _build_cached_neighbor_graph(self, coords, types, box, n_nodes):
        """Build a cutoff+skin graph and cache topology plus periodic images."""
        graph = self._build_graph(
            coords,
            types.reshape(1, -1),
            box,
            self.cutoff + self.neighbor_skin,
            pair_excl=self._pair_excl,
            compact=True,
        )
        graph = self._order_graph(graph, n_nodes)
        graph = replace(graph, n_local=graph.n_node)
        graph = self._attach_destination_sorted_csr(graph, n_nodes)

        flat_coords = coords.reshape(n_nodes, 3)
        source, destination = graph.edge_index
        # The image shift is constant while the cell is fixed. Positions are
        # unwrapped by PyDyn, so the displacement since rebuild is continuous.
        image_shift = (
            graph.edge_vec.to(flat_coords.dtype)
            - (flat_coords[source] - flat_coords[destination])
        ).contiguous()
        self._neighbor_cache = {
            "graph": graph,
            "image_shift": image_shift,
            "reference_coords": flat_coords.clone(),
            "reference_box": None if box is None else box.clone(),
            "reference_types": types.clone(),
            "active_mask": None,
            "active_index": None,
            "active_graph": None,
            "canonical_static": None,
        }
        self.graph_rebuild_count += 1

    def _neighbor_cache_is_valid(self, coords, box, types):
        """Use one device scalar decision, matching a Verlet-list rebuild test."""
        cache = self._neighbor_cache
        if cache is None:
            return False
        if tuple(coords.shape) != (1, cache["reference_coords"].shape[0], 3):
            return False
        reference_box = cache["reference_box"]
        if (box is None) != (reference_box is None):
            return False
        changed = torch.zeros((), dtype=torch.bool, device=self.device)
        if box is not None:
            # Conservative and exact for NPT: cell changes rebuild immediately.
            changed = torch.any(box != reference_box)
        changed = changed | torch.any(types != cache["reference_types"])
        displacement = coords.reshape(-1, 3) - cache["reference_coords"]
        limit2 = (0.5 * self.neighbor_skin) ** 2
        changed = changed | (torch.max(torch.sum(displacement * displacement, dim=1)) > limit2)
        return not bool(changed.item())

    def _neighbor_cache_status(
        self, coords, box, types, n_nodes, *, static_fields=False
    ):
        """Return both Verlet and cutoff-topology status after one GPU sync.

        The old steady path read these two booleans separately.  Computing the
        current edge vectors once and copying a two-value status tensor keeps
        the exact decisions while cutting the synchronization count in half.
        ``static_fields`` is used only by the restricted geometry-only NVE
        path, whose integrator cannot change box, species or PBC.
        """
        cache = self._neighbor_cache
        if cache is None:
            return None
        if tuple(coords.shape) != (1, cache["reference_coords"].shape[0], 3):
            return None
        reference_box = cache["reference_box"]
        if (box is None) != (reference_box is None):
            return None

        if static_fields:
            rebuild = torch.zeros((), dtype=torch.bool, device=self.device)
        else:
            rebuild = torch.any(types != cache["reference_types"])
            if box is not None:
                rebuild = rebuild | torch.any(box != reference_box)
        flat_coords = coords.reshape(n_nodes, 3)
        displacement = flat_coords - cache["reference_coords"]
        limit2 = (0.5 * self.neighbor_skin) ** 2
        rebuild = rebuild | (
            torch.max(torch.sum(displacement * displacement, dim=1)) > limit2
        )

        skin_graph = cache["graph"]
        source, destination = skin_graph.edge_index
        edge_vec = (
            flat_coords[source]
            - flat_coords[destination]
            + cache["image_shift"]
        )
        active = skin_graph.edge_mask & (
            torch.sum(edge_vec * edge_vec, dim=1) < self.cutoff * self.cutoff
        )
        cached_active = cache["active_mask"]
        topology_changed = (
            torch.ones((), dtype=torch.bool, device=self.device)
            if cached_active is None
            else torch.any(active != cached_active)
        )
        host_status = torch.stack((rebuild, topology_changed)).cpu()
        return (
            bool(host_status[0]),
            bool(host_status[1]),
            active,
            edge_vec,
        )

    def _refresh_active_topology(self, active, n_nodes):
        """Compact one changed cutoff topology and cache both CSR views."""
        cache = self._neighbor_cache
        skin_graph = cache["graph"]
        active_index = torch.nonzero(active, as_tuple=False).flatten()
        edge_index = skin_graph.edge_index[:, active_index].contiguous()

        # Filtering a destination-major graph preserves destination order. Map
        # the cached source permutation through the compacted edge indices, so
        # cache hits require no global sort.
        compact_rank = torch.cumsum(active.to(torch.int64), dim=0) - 1
        source_order_full = skin_graph.source_order.to(torch.int64)
        source_order = compact_rank[
            source_order_full[active[source_order_full]]
        ].to(skin_graph.edge_index.dtype).contiguous()
        graph = replace(
            skin_graph,
            edge_index=edge_index,
            edge_vec=torch.empty(
                edge_index.shape[1], 3, dtype=self.edge_dtype, device=self.device
            ),
            edge_mask=torch.ones(
                edge_index.shape[1], dtype=torch.bool, device=self.device
            ),
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
            destination_sorted=False,
        )
        graph = self._attach_destination_sorted_csr(
            graph, n_nodes, source_order=source_order
        )
        cache["active_mask"] = active.clone()
        cache["active_index"] = active_index
        cache["active_graph"] = graph
        cache["canonical_static"] = None
        self.topology_rebuild_count += 1

    def _graph_from_neighbor_cache(self, coords, n_nodes):
        """Filter a cached skin graph at the exact model cutoff in O(E)."""
        cache = self._neighbor_cache
        skin_graph = cache["graph"]
        flat_coords = coords.reshape(n_nodes, 3)
        source, destination = skin_graph.edge_index
        edge_vec = (
            flat_coords[source]
            - flat_coords[destination]
            + cache["image_shift"]
        )
        active = skin_graph.edge_mask & (
            torch.sum(edge_vec * edge_vec, dim=1) < self.cutoff * self.cutoff
        )
        cached_active = cache["active_mask"]
        if cached_active is None or bool(torch.any(active != cached_active).item()):
            self._refresh_active_topology(active, n_nodes)
        else:
            self.topology_reuse_count += 1
        graph = cache["active_graph"]
        compact_edge_vec = edge_vec[cache["active_index"]].to(
            self.edge_dtype
        ).contiguous()
        return replace(graph, edge_vec=compact_edge_vec)

    def _reuse_neighbor_cache(
        self, active, edge_vec, n_nodes, *, topology_changed
    ):
        """Finish a cache hit using status already synchronized to the host."""
        cache = self._neighbor_cache
        if topology_changed:
            self._refresh_active_topology(active, n_nodes)
        else:
            self.topology_reuse_count += 1
        graph = cache["active_graph"]
        compact_edge_vec = edge_vec[cache["active_index"]].to(
            self.edge_dtype
        ).contiguous()
        return replace(graph, edge_vec=compact_edge_vec)

    def _make_graph(self, coords, types, box, n_nodes, *, static_fields=False):
        """Return the exact-cutoff graph, optionally reusing a Verlet skin."""
        if self.neighbor_skin == 0:
            graph = self._build_graph(
                coords,
                types.reshape(1, -1),
                box,
                self.cutoff,
                pair_excl=self._pair_excl,
                compact=True,
            )
            graph = self._order_graph(graph, n_nodes)
            graph = replace(
                graph,
                edge_vec=graph.edge_vec.to(self.edge_dtype).contiguous(),
                n_local=graph.n_node,
            )
            self.graph_rebuild_count += 1
            return self._attach_destination_sorted_csr(graph, n_nodes)

        status = self._neighbor_cache_status(
            coords,
            box,
            types,
            n_nodes,
            static_fields=static_fields,
        )
        if status is None or status[0]:
            self._build_cached_neighbor_graph(coords, types, box, n_nodes)
            return self._graph_from_neighbor_cache(coords, n_nodes)

        self.graph_reuse_count += 1
        _, topology_changed, active, edge_vec = status
        return self._reuse_neighbor_cache(
            active,
            edge_vec,
            n_nodes,
            topology_changed=topology_changed,
        )

    def _to_canonical_graph(self, graph, n_nodes):
        """Lower our already-validated compact graph without tensor-to-host reads."""
        input_storage_count = graph.edge_index.shape[1]
        if input_storage_count >= 2:
            cache = self._neighbor_cache if self.neighbor_skin > 0 else None
            use_static = (
                cache is not None
                and cache["active_graph"] is not None
                and graph.edge_index is cache["active_graph"].edge_index
            )
            if use_static and cache["canonical_static"] is not None:
                source, source_order = cache["canonical_static"]
            else:
                source = graph.edge_index[0].to(torch.uint32).contiguous()
                source_order = graph.source_order.to(torch.uint32).contiguous()
                if use_static:
                    cache["canonical_static"] = (source, source_order)
            edge_vec = graph.edge_vec.to(torch.float32).contiguous()
        else:
            storage_edge_count = 2
            source = torch.zeros(
                storage_edge_count, dtype=torch.uint32, device=self.device
            )
            edge_vec = torch.zeros(
                storage_edge_count, 3, dtype=torch.float32, device=self.device
            )
            source_order = torch.arange(
                storage_edge_count, dtype=torch.int64, device=self.device
            ).to(torch.uint32)
            if input_storage_count:
                source[:input_storage_count] = graph.edge_index[
                    0, :input_storage_count
                ].to(torch.uint32)
                edge_vec[:input_storage_count] = graph.edge_vec[
                    :input_storage_count
                ].to(torch.float32)
                source_order[:input_storage_count] = graph.source_order[
                    :input_storage_count
                ].to(torch.uint32)
        return self._canonical_graph_type(
            n_node=graph.n_node.contiguous(),
            n_local=graph.n_local.contiguous(),
            source=source,
            edge_vec=edge_vec,
            destination_row_ptr=graph.destination_row_ptr.contiguous(),
            source_row_ptr=graph.source_row_ptr.contiguous(),
            source_order=source_order,
        )

    def _validate_state(self, state):
        if state.N < 1 or state.r.shape != (state.N, 3) or state.box.shape != (3, 3):
            raise ValueError("Expected nonempty (N,3) positions and row-vector (3,3) cell")
        for value in (state.r, state.box, state.atomic_number):
            if not isinstance(value, cp.ndarray) or value.device.id != torch.cuda.current_device():
                raise ValueError("State and model must reside on the same CUDA device")
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("PyDyn DPA4C geometry must be float64")
        if state.atomic_number.dtype.kind not in "iu":
            raise ValueError("Atomic numbers must have an integer dtype")
        # Checkpoint restore puts even the three PBC flags on CuPy. Only this
        # small metadata crosses to host; positions/forces stay on the GPU.
        pbc = np.asarray(cp.asnumpy(state.pbc), dtype=bool)
        if pbc.shape != (3,) or (pbc.any() and not pbc.all()):
            raise ValueError("DPA4C supports full PBC or fully nonperiodic, not partial PBC")
        invalid_geometry = (~cp.isfinite(state.r).all()) | (
            ~cp.isfinite(state.box).all()
        )
        if pbc.all():
            invalid_geometry = invalid_geometry | (cp.linalg.det(state.box) <= 0)
        if bool(invalid_geometry):
            raise ValueError(
                "Geometry must be finite and a periodic cell must be right-handed"
            )
        return pbc

    def need_compute(self, state, context, properties):
        """Exact geometry cache; tiny MD displacements must never be discarded."""
        if set(properties) - set(self.implemented_properties):
            raise ValueError("DPA4C only provides potential_energy, forces and virial")
        return not (self.cache_matches(state, context)
                    and all(p in self.results for p in properties))

    def checkpoint_identity(self):
        return {"model_sha256": self.sha256, "adapter": self.physical_id,
                "cutoff": self.cutoff, "neighbor_skin": self.neighbor_skin}

    def cache_parameter_key(self):
        return (id(self._backend), self.physical_id, self.cutoff, self.neighbor_skin)

    def invalidate_results(self):
        super().invalidate_results()
        # Species/PBC may have changed in place. Refresh static Torch inputs,
        # retaining the independently validated neighbor cache.
        self._fast_arrays = None

    def _prepare_fast_inputs(self, state):
        """Validate static state fields and retain zero-copy Torch views."""
        pbc = self._validate_state(state)
        numbers = cupy_to_torch(state.atomic_number, dtype=torch.int64)
        if numbers.shape != (state.N,):
            raise ValueError("Invalid atomic-number shape")
        safe_numbers = torch.clamp(numbers, 0, self._type_lookup.shape[0] - 1)
        types = self._type_lookup[safe_numbers]
        invalid_types = torch.any(
            (numbers != safe_numbers) | (numbers < 1) | (types < 0)
        )
        if bool(invalid_types.item()):
            raise ValueError("Invalid atomic number or element absent from DPA4C type_map")

        self._fast_arrays = (state.r, state.box, state.atomic_number)
        self._fast_pbc_object = state.pbc
        self._fast_pbc = pbc.copy()
        self._fast_coords = cupy_to_torch(state.r).reshape(1, state.N, 3)
        self._fast_box = (
            cupy_to_torch(state.box).reshape(1, 3, 3) if pbc.all() else None
        )
        self._fast_types = types
        return pbc, self._fast_coords, self._fast_box, types

    def _fast_inputs_match(self, state):
        """Check CPU-visible layout invariants without launching or syncing CUDA."""
        return (
            self._fast_arrays is not None
            and state.r is self._fast_arrays[0]
            and state.box is self._fast_arrays[1]
            and state.atomic_number is self._fast_arrays[2]
            and state.pbc is self._fast_pbc_object
            and state.N == self._fast_coords.shape[1]
            and state.r.shape == (state.N, 3)
            and state.box.shape == (3, 3)
            and state.r.dtype == cp.float64
            and state.box.dtype == cp.float64
        )

    def _evaluate_prepared(
        self,
        state,
        properties,
        pbc,
        coords,
        box,
        types,
        *,
        publish_snapshot,
        static_fields=False,
        defer_finite=False,
        materialize_all=True,
    ):
        """Execute graph refresh and AOTI using already prepared inputs."""
        self.state, self.results = None, {}
        with torch.no_grad():
            graph = self._make_graph(
                coords,
                types,
                box,
                state.N,
                static_fields=static_fields,
            )
            self._last_edge_count = graph.destination_row_ptr[-1]
            if self.metadata["lower_input_kind"] == "dpa4c_canonical":
                compact = self._to_canonical_graph(graph, state.N)
                inputs = (
                    types,
                    compact.n_node,
                    compact.n_local,
                    compact.source,
                    compact.edge_vec,
                    compact.destination_row_ptr,
                    compact.source_row_ptr,
                    compact.source_order,
                )
            else:
                inputs = (
                    types,
                    graph.n_node,
                    graph.n_node,
                    graph.edge_index,
                    graph.edge_vec,
                    graph.edge_mask,
                    graph.destination_order,
                    graph.destination_row_ptr,
                    graph.source_order,
                    graph.source_row_ptr,
                    None,
                    None,
                    None,
                )
            outputs = self._backend._pt2_runner(*inputs)

        energy, force, virial = (
            outputs[key] for key in ("energy", "force", "virial")
        )
        if (
            energy.numel() != 1
            or tuple(force.shape) not in ((state.N, 3), (1, state.N, 3))
            or tuple(virial.shape)
            not in ((9,), (3, 3), (1, 9), (1, 3, 3))
        ):
            raise ValueError("Unexpected DPA4C energy/force/virial output shape")
        if any(not value.is_cuda for value in (energy, force, virial)):
            raise ValueError("DPA4C returned non-CUDA outputs")
        output_values = {
            POTENTIAL_ENERGY: energy,
            FORCES: force,
            VIRIAL: virial,
        }
        materialized_properties = (
            self.implemented_properties if materialize_all and publish_snapshot else properties
        )
        checked = [output_values[prop] for prop in materialized_properties]
        if not checked:
            checked = [energy, force, virial]
        finite_outputs = torch.isfinite(checked[0]).all()
        for value in checked[1:]:
            finite_outputs = finite_outputs & torch.isfinite(value).all()
        if defer_finite and self._batch_active:
            self._pending_finite = (
                finite_outputs
                if self._pending_finite is None
                else self._pending_finite & finite_outputs
            )
        elif not bool(finite_outputs.item()):
            raise ValueError("DPA4C returned nonfinite or non-CUDA outputs")

        # Materialize only requested properties. The AOTI kernel produces all
        # three, but an NVE force step must not pay for two unused FP64 copies.
        if POTENTIAL_ENERGY in materialized_properties:
            self.results[POTENTIAL_ENERGY] = torch_to_cupy(
                energy.reshape(()), dtype=cp.float64
            )
        if FORCES in materialized_properties:
            self.results[FORCES] = torch_to_cupy(
                force.reshape(state.N, 3), dtype=cp.float64
            )
        if VIRIAL in materialized_properties:
            self.results[VIRIAL] = torch_to_cupy(
                virial.reshape(3, 3), dtype=cp.float64
            )
        if publish_snapshot:
            self.state = InputSnapshot(state, None, self.cache_state_fields,
                                       self.cache_context_fields, self.cache_parameter_key())
        self.evaluation_count += 1

    def compute(self, state, context, properties=None):
        if torch.are_deterministic_algorithms_enabled() != self._deterministic:
            raise RuntimeError("Do not change the determinism policy of an existing DPA4C provider")
        properties = self.resolve_properties(properties)
        if not self.need_compute(state, context, properties):
            return
        self.invalidate_results()
        pbc, coords, box, types = self._prepare_fast_inputs(state)
        self._evaluate_prepared(
            state,
            properties,
            pbc,
            coords,
            box,
            types,
            publish_snapshot=True,
            static_fields=False,
            defer_finite=False,
        )

    def begin_batch(self):
        """Defer fresh-call finite scalar reads to the run boundary."""
        if self._batch_active:
            raise RuntimeError("DPA4C evaluation batches cannot be nested")
        self._batch_active = True
        self._pending_finite = None

    def end_batch(self):
        """Synchronize once and validate all fresh outputs from this run."""
        try:
            if (
                self._pending_finite is not None
                and not bool(self._pending_finite.item())
            ):
                self.state, self.results = None, {}
                raise ValueError("DPA4C returned nonfinite or non-CUDA outputs")
        finally:
            self._batch_active = False
            self._pending_finite = None

    def compute_fresh(self, state, context, properties=None):
        """Evaluate after ``OptimizedVelocityVerlet`` changed positions.

        The fast integrator has no hooks or constraints and modifies only
        ``r`` and ``p``.  Therefore array identity, species, PBC and cell stay
        invariant; retaining their validated Torch views avoids repeated GPU
        reductions, scalar reads and geometry snapshots.  A changed array
        container falls back to the full validation path.
        """
        if torch.are_deterministic_algorithms_enabled() != self._deterministic:
            raise RuntimeError(
                "Do not change the determinism policy of an existing DPA4C provider"
            )
        properties = self.resolve_properties(properties)
        if set(properties) - set(self.implemented_properties):
            raise ValueError(
                "DPA4C only provides potential_energy, forces and virial"
            )
        self.state, self.results = None, {}
        static_fields = not self.publish_fresh_cache and self._fast_inputs_match(state)
        if static_fields:
            pbc = self._fast_pbc
            coords = self._fast_coords
            box = self._fast_box
            types = self._fast_types
        else:
            pbc, coords, box, types = self._prepare_fast_inputs(state)
        self._evaluate_prepared(
            state,
            properties,
            pbc,
            coords,
            box,
            types,
            publish_snapshot=self.publish_fresh_cache,
            static_fields=static_fields,
            defer_finite=not self.publish_fresh_cache,
            materialize_all=False,
        )
