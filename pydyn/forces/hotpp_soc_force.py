"""Frozen eager HOTPP SOC magnetic fields for the ordinary SIB integrator."""

import copy
import hashlib
from io import BytesIO
import math
from pathlib import Path

import cupy as cp
import torch

from .ml import TorchMLForceModel
from .checkpoint import eager_model_fingerprint, neighbor_identity
from ._fixed_spin import fixed_spin_inputs, validate_spin_geometry, validate_spin_packet
from ._validation import validate_neighbor_packet
from .properties import MAGNETIC_ENERGY, MAGNETIC_FORCES, POTENTIAL_ENERGY, SPIN_TORQUES


class EagerSOCMiaoForceModel(TorchMLForceModel):
    """Own a frozen FP32 CUDA eager HOTPP model.

    Provide an already loaded eager module or a trusted ``model_file``
    created with ``torch.save(model, path)``. A loaded module supplied by the
    caller is copied. An external model file is fingerprinted from the exact
    bytes used for loading. Input magnetic moments remain differentiable.
    HOTPP's original ``magnetic_forces_p = -dE/dm`` is retained in full, and
    ``spin_torques = nominal_moment * magnetic_forces`` supplies existing SIB.
    No direction projection or cross product is applied here. The original
    model's feature definitions, including any internal normalization, remain
    unchanged. Intermediate m is always nominal_moment * spin.vector.

    This field adapter deliberately evaluates every request with fresh owned
    inputs and a fresh graph, including identical states. Only the independent
    neighbor provider may reuse topology under its own geometry checks.
    It supplies energy and magnetic fields, not atomic forces or virial.
    Supply the original input ``cutoff`` in Angstrom if the eager module has
    no exported ``cutoff`` attribute. Unknown neighbors must declare full
    directed-list semantics and a cutoff covering this value. The input graph
    includes only edges within the model cutoff.
    """

    implemented_properties = [POTENTIAL_ENERGY, MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES]
    cache_state_fields = None
    cache_context_fields = frozenset()

    def __init__(self, neighbor_list, model=None, *, model_file=None, cutoff=None, magnetic_mask=None):
        super().__init__()
        if (model is None) == (model_file is None):
            raise ValueError("Provide exactly one of model or model_file")
        if getattr(neighbor_list, "list_type", None) != "full":
            raise ValueError("Eager HOTPP SOC requires a full directed neighbor list")
        self._checkpoint_model_sha256 = None
        if model_file is not None:
            artifact = Path(model_file).read_bytes()
            self._checkpoint_model_sha256 = hashlib.sha256(artifact).hexdigest()
            model = torch.load(BytesIO(artifact), map_location="cpu", weights_only=False)
        if not isinstance(model, torch.nn.Module) or isinstance(model, torch.jit.ScriptModule):
            raise TypeError("Provide an eager torch.nn.Module or trusted eager model_file")
        if model_file is None:
            model = copy.deepcopy(model)
        self.device = torch.cuda.current_device()
        self.model = model.to(device=f"cuda:{self.device}", dtype=torch.float32)
        self.model.eval().requires_grad_(False)
        # Training-time eager MultiAtomicModule need not serialize a cutoff;
        # callers must supply its original input configuration in that case.
        model_cutoff = getattr(self.model, "cutoff", None) if cutoff is None else cutoff
        if model_cutoff is None:
            raise ValueError("Provide the original input cutoff for an eager model without cutoff metadata")
        self.cutoff = float(model_cutoff)
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("HOTPP cutoff must be finite and positive")
        self.neighbor_list = neighbor_list
        self.magnetic_mask = None if magnetic_mask is None else cp.array(magnetic_mask, copy=True)
        self.evaluation_count = 0

    def checkpoint_identity(self):
        weights = (eager_model_fingerprint(self.model) if self._checkpoint_model_sha256 is None
                   else {"artifact_sha256": self._checkpoint_model_sha256})
        return {"weights": weights, "cutoff": self.cutoff,
                "neighbors": neighbor_identity(self.neighbor_list),
                "magnetic_mask": None if self.magnetic_mask is None else cp.asnumpy(self.magnetic_mask)}

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.cutoff, "full")

    def _build_fresh_input(self, state, spin):
        i, j, offset = validate_neighbor_packet(
            self.neighbor_list.find_neighbor(state), state, consumer="Eager HOTPP SOC")
        if i.size:
            displacement = state.r[j] - state.r[i] + offset
            squared_distance = cp.sum(displacement * displacement, axis=1)
            inside = squared_distance < self.cutoff * self.cutoff
            i, j, offset = i[inside], j[inside], offset[inside]

        def owned(value, dtype):
            return self.cupy_to_torch(value, dtype=dtype).detach().clone()

        device = f"cuda:{self.device}"
        return {
            "atomic_number": owned(state.atomic_number, torch.int64),
            "idx_i": owned(i, torch.int64),
            "idx_j": owned(j, torch.int64),
            "coordinate": owned(state.r, torch.float32),
            "offset": owned(offset, torch.float32),
            "cell": owned(state.box, torch.float32).reshape(1, 3, 3),
            "scaling": torch.eye(3, dtype=torch.float32, device=device).reshape(1, 3, 3),
            "volume": owned(state.volume.reshape(1), torch.float32),
            "spin": owned(spin.spins, torch.float32).requires_grad_(True),
            "n_atoms": torch.tensor([state.N], dtype=torch.int64, device=device),
            "n_edges": torch.tensor([i.size], dtype=torch.int64, device=device),
            "batch": torch.zeros(state.N, dtype=torch.int64, device=device),
            "n_batch": torch.tensor(1, dtype=torch.int64, device=device),
            "n_dim": torch.tensor(3, dtype=torch.int64, device=device),
        }

    def compute(self, state, context, properties=None):
        # No output cache: HOTPP may add derived entries to its input dictionary
        # and autograd consumes the graph. Neither is reused on the next call.
        self.invalidate_results()
        try:
            requested = self.resolve_properties(properties)
            if set(requested) - set(self.implemented_properties):
                raise ValueError("Unsupported eager SOC field property request")
            validate_spin_geometry(state)
            spin, _ = fixed_spin_inputs(state, self.magnetic_mask)
            if state.N < 1 or state.r.device.id != self.device or torch.cuda.current_device() != self.device:
                raise ValueError("State and eager SOC model must share the current CUDA device and be nonempty")
            if getattr(self.neighbor_list, "list_type", None) != "full":
                raise ValueError("Eager HOTPP SOC requires a full directed neighbor list")
            neighbor_cutoff = getattr(self.neighbor_list, "cutoff", getattr(self.neighbor_list, "rc", None))
            if neighbor_cutoff is None or not math.isfinite(float(neighbor_cutoff)) or float(neighbor_cutoff) < self.cutoff:
                raise ValueError("Neighbor cutoff must cover the HOTPP model cutoff")
            # Parameter freezing is independent of autograd on fresh m. This
            # also supports callers whose surrounding context uses no_grad.
            with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cuda", enabled=False):
                inputs = self._build_fresh_input(state, spin)
                outputs = self.model(inputs, ["energy", "magnetic_forces"], create_graph=False)
            energy, force = outputs["energy_p"], outputs["magnetic_forces_p"]
            for value, shape, name in ((energy, (1,), "energy_p"),
                                       (force, (state.N, 3), "magnetic_forces_p")):
                if (type(value) is not torch.Tensor or tuple(value.shape) != shape
                        or value.dtype != torch.float32 or value.device.index != self.device
                        or not value.is_cuda):
                    raise ValueError(f"HOTPP {name} must be an FP32 CUDA tensor with shape {shape}")
            # Copy even after conversion: historical outputs cannot alias model
            # buffers, input storage, or each other's force/field arrays.
            fm = self.torch_to_result_array(force).copy()
            e = self.torch_to_result_array(energy[0]).copy()
            packet = {POTENTIAL_ENERGY: e, MAGNETIC_ENERGY: e.copy(),
                      MAGNETIC_FORCES: fm,
                      SPIN_TORQUES: spin.magnitude[:, None] * fm}
            validate_spin_packet(packet, state)
            self.results.update(packet)
            self.evaluation_count += 1
        except BaseException:
            self.invalidate_results()
            raise
