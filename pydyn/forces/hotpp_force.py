from __future__ import annotations

import hashlib
import operator
from inspect import getattr_static as _static_method
from io import BytesIO
from pathlib import Path

import cupy as cp
import torch

from .ml import TorchMLForceModel
from .checkpoint import eager_model_fingerprint, neighbor_identity
from .cache import GEOMETRY_FIELDS, InputSnapshot, neighbor_parameter_key
from .properties import (
    FORCES,
    MAGNETIC_ENERGY,
    MAGNETIC_FORCES,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)


class MiaoForceModel(TorchMLForceModel):

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.cutoff, "full")

    property_map = {
        POTENTIAL_ENERGY: "energy",
        FORCES: FORCES,
        VIRIAL: VIRIAL,
        SPIN_TORQUES: SPIN_TORQUES,
        MAGNETIC_FORCES: "magnetic_forces",
        MAGNETIC_ENERGY: "energy",
    }

    def __init__(
        self,
        neighbor_list,
        model_file: str = "model.pt",
        spin: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        if type(self).load_torchscript_model is TorchMLForceModel.load_torchscript_model:
            artifact = Path(model_file).read_bytes()
            self._checkpoint_model_sha256 = hashlib.sha256(artifact).hexdigest()
            self.model = self.load_torchscript_model(BytesIO(artifact))
        else:
            self.model = self.load_torchscript_model(model_file)
        self.cutoff = float(self.model.cutoff.detach().cpu().numpy())
        self.spin = spin
        self.neighbor_list = neighbor_list
        self.implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
        if self.spin:
            self.implemented_properties.extend(
                [SPIN_TORQUES, MAGNETIC_FORCES, MAGNETIC_ENERGY]
            )

    def checkpoint_identity(self):
        return {"artifact_sha256": self._checkpoint_model_sha256, "spin": self.spin,
                "cutoff": self.cutoff, "neighbors": neighbor_identity(self.neighbor_list)}

    def map_properties(self, properties):
        model_properties = super().map_properties(properties)
        if any(
            prop in properties
            for prop in (FORCES, VIRIAL, SPIN_TORQUES, MAGNETIC_FORCES)
        ):
            if "energy" not in model_properties:
                model_properties.insert(0, "energy")
        return model_properties

    cache_context_fields = frozenset()

    @property
    def cache_state_fields(self):
        return GEOMETRY_FIELDS | ({"spin.spins"} if self.spin else set())

    def cache_parameter_key(self):
        return (self.spin, self.cutoff, id(self.model), neighbor_parameter_key(self.neighbor_list))

    def build_input(self, state, context, properties):
        if getattr(self.neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        idx_i, idx_j, offset = self.neighbor_list.find_neighbor(state)
        data = {
            "atomic_number": self.cupy_to_torch(state.atomic_number),
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_model_tensor(state.r),
            "n_atoms": torch.tensor([state.N], dtype=torch.long, device="cuda"),
            "offset": self.cupy_to_model_tensor(offset),
            "cell": self.cupy_to_model_tensor(state.box).view(1, 3, 3),
            "scaling": torch.eye(3, dtype=torch.float32, device="cuda").view(1, 3, 3),
            "batch": torch.zeros(state.N, dtype=torch.long, device="cuda"),
            "volume": torch.tensor(
                [state.volume.item()], dtype=torch.float32, device="cuda"
            ),
        }
        if self.spin:
            spin = state.get_extension("spin", required=True)
            data["spin"] = self.cupy_to_model_tensor(spin.spins)
        return data

    def run_model(self, inputs, model_properties):
        if self.spin:
            # Directional and geometry derivatives can specialize shared spin
            # features without the radial gradient needed by magnetic_forces.
            # Use one unoptimized execution path for a spin model's requests.
            with torch.jit.optimized_execution(False):
                return self.model(inputs, model_properties, create_graph=False)
        return self.model(inputs, model_properties, create_graph=False)

    def update_results(self, outputs, properties, state, context):
        if "energy_p" in outputs:
            energy = self.torch_to_result_array(outputs["energy_p"][0])
            self.results[POTENTIAL_ENERGY] = energy
            if self.spin:
                self.results[MAGNETIC_ENERGY] = energy
        if FORCES in properties:
            self.results[FORCES] = self.torch_to_result_array(outputs["forces_p"])
        if VIRIAL in properties:
            # stress = self.torch_to_result_array(outputs["stress_p"][0])
            # self.results["virial"] = -state.volume * stress
            self.results[VIRIAL] = self.torch_to_result_array(outputs["virial_p"][0])
        if SPIN_TORQUES in properties:
            self.results[SPIN_TORQUES] = self.torch_to_result_array(
                outputs["spin_torques_p"]
            )
        if MAGNETIC_FORCES in properties:
            self.results[MAGNETIC_FORCES] = self.torch_to_result_array(
                outputs["magnetic_forces_p"]
            )


class OptimizedMiaoForceModel(TorchMLForceModel):
    """PyDyn adapter for HotPP's opt-in compiled CUDA Graph runtime.

    The model must be an eager, frozen ordinary MiaoNet (or a trusted file
    produced by ``torch.save(model)``), not the legacy frozen TorchScript
    archive. Runtime properties are fixed at construction because CUDA Graph
    capture cannot change output/gradient structure between MD steps.
    With a compatible HotPP build, flash and fused accept compensated=True
    independently of radial_table. The native_cuda backend evaluates the
    Bessel MLP directly by default. Set radial_table="inline" for interpolation.
    Recreate the provider to change backend, interpolation or precision.
    """

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.cutoff, "full")

    property_map = MiaoForceModel.property_map
    resident_hotpp_abi = 1
    geometry_only = True
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()
    publish_fresh_cache = False

    def __init__(
        self,
        neighbor_list,
        model=None,
        *,
        model_file=None,
        runtime_properties=(POTENTIAL_ENERGY, FORCES),
        compile_model=True,
        flatten=True,
        capacity_multiple=256,
        capacity_factor=1.2,
        fuse_radial=False,
        backend="fast",
        radial_table=False,
        compensated=False,
        resident_edge_capacity=None,
        native_bridge=True,
        native_cell_cache=True,
        native_displacement=True,
        publish_fresh_cache=False,
    ) -> None:
        super().__init__()
        if (model is None) == (model_file is None):
            raise ValueError("Provide exactly one of model or model_file")
        if type(native_bridge) is not bool:
            raise TypeError("native_bridge must be a bool")
        if type(native_cell_cache) is not bool:
            raise TypeError("native_cell_cache must be a bool")
        if type(native_displacement) is not bool:
            raise TypeError("native_displacement must be a bool")
        # Only a resident execution choice. Scientific checkpoint identity is
        # unchanged if the optional native I/O kernels are unavailable.
        self.native_bridge = native_bridge and backend == "native_cuda"
        self.native_cell_cache = self.native_bridge and native_cell_cache
        self.native_displacement = self.native_cell_cache and native_displacement
        if type(compensated) is not bool:
            raise TypeError("compensated must be a bool")
        if compensated and backend not in ("flash", "fused", "native_cuda"):
            raise ValueError("compensated=True requires flash, fused or native_cuda")
        if backend == "native_cuda" and (fuse_radial or (radial_table is not False and radial_table != "inline")):
            raise ValueError("native_cuda requires radial_table=False or 'inline' without fuse_radial")
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        if resident_edge_capacity is not None:
            if isinstance(resident_edge_capacity, bool) or not 0 < operator.index(resident_edge_capacity) <= 2**31 - 1:
                raise ValueError("resident_edge_capacity must be a positive int32 edge count")
            resident_edge_capacity = operator.index(resident_edge_capacity)
        self.resident_edge_capacity = resident_edge_capacity
        self._checkpoint_model_sha256 = None
        if model_file is not None:
            artifact = Path(model_file).read_bytes()
            self._checkpoint_model_sha256 = hashlib.sha256(artifact).hexdigest()
            model = torch.load(BytesIO(artifact), map_location="cuda", weights_only=False)
        if isinstance(model, torch.jit.ScriptModule):
            raise TypeError(
                "OptimizedMiaoForceModel needs an eager HotPP model; use "
                "MiaoForceModel for a frozen TorchScript model.pt"
            )
        model = model.cuda().eval().requires_grad_(False)
        model_properties = [self.property_map.get(p, p) for p in runtime_properties]
        allowed = {POTENTIAL_ENERGY, FORCES, VIRIAL}
        if not runtime_properties or set(runtime_properties) - allowed:
            raise ValueError(
                "runtime_properties must be a nonempty subset of "
                "potential_energy, forces and virial"
            )
        if len(set(runtime_properties)) != len(runtime_properties):
            raise ValueError("runtime_properties must not contain duplicates")
        if any(p in runtime_properties for p in (FORCES, VIRIAL)):
            if POTENTIAL_ENERGY not in runtime_properties:
                runtime_properties = (POTENTIAL_ENERGY, *runtime_properties)
                model_properties = ["energy", *model_properties]

        from hotpp.inference import PreparedInference

        self.publish_fresh_cache = bool(publish_fresh_cache)
        self.runtime_properties = tuple(runtime_properties)
        self.implemented_properties = list(self.runtime_properties)
        self.neighbor_list = neighbor_list
        self.cutoff = float(model.cutoff)
        neighbor_cutoff = getattr(
            neighbor_list, "cutoff", getattr(neighbor_list, "rc", None)
        )
        if neighbor_cutoff is not None and abs(float(neighbor_cutoff) - self.cutoff) > 1e-7:
            raise ValueError(
                f"Neighbor physical cutoff {neighbor_cutoff} differs from model cutoff {self.cutoff}"
            )
        # PyDyn always stages variable-length inputs. HotPP auto selects Flash
        # for this contract. Pin that choice before any optional library probe.
        runtime_backend = "flash" if backend == "auto" else backend
        self.runtime = PreparedInference(
            model,
            compile_model=compile_model,
            flatten=flatten,
            properties=model_properties,
            capacity_multiple=capacity_multiple,
            capacity_factor=capacity_factor,
            static_input_keys=("atomic_number", "n_atoms", "batch", "scaling"),
            staged_inputs=True,
            **({"backend": runtime_backend, "radial_table": radial_table}
               if backend != "fast" or radial_table else {}),
            **({"compensated": True} if compensated else {}),
            **({"fuse_radial": True} if fuse_radial else {}),
        )
        self.model = model
        self.state = None
        self._static_inputs = None
        self._static_numbers = None
        self.evaluation_count = 0
        self._checkpoint_inference_options = {
            "compile_model": bool(compile_model), "flatten": bool(flatten),
            "capacity_multiple": capacity_multiple, "capacity_factor": capacity_factor,
            "fuse_radial": bool(fuse_radial), "backend": backend, "radial_table": radial_table,
        }
        self.physical_id = (
            "hotpp:optimized-v1:"
            f"properties={','.join(model_properties)}:"
            f"compile={bool(compile_model)}:flatten={bool(flatten)}:"
            f"radial={bool(fuse_radial)}:backend={backend}:table={radial_table}"
        )
        # Omission means disabled, including checkpoints from earlier PyDyn builds.
        if compensated:
            self._checkpoint_inference_options["compensated"] = True
            self.physical_id += ":compensated=True"

        if backend == "native_cuda":
            self._check_native_options()
        elif getattr(self.runtime, "backend", None) == "native_cuda":
            raise RuntimeError("HotPP native_cuda requires explicit backend selection")

    def _check_native_options(self):
        from hotpp.native_cuda import NativeInference

        options = self._checkpoint_inference_options
        rt = self.runtime
        if (getattr(rt, "backend", None) != "native_cuda"
                or type(getattr(rt, "native", None)) is not NativeInference
                or rt.radial_table != options["radial_table"]
                or getattr(rt.native, "radial_table", "inline") != options["radial_table"]
                or rt.compensated != options.get("compensated", False)
                or rt.native.compensated != rt.compensated
                or tuple(rt.native.properties) != tuple(rt.properties)
                or rt.native.device != rt.model_device or rt.native.cutoff != self.cutoff):
            raise ValueError("HotPP native_cuda backend, radial_table or compensated setting changed")

    def checkpoint_identity(self):
        if self._checkpoint_inference_options["backend"] == "native_cuda":
            self._check_native_options()
        if getattr(self.runtime, "compensated", False) != self._checkpoint_inference_options.get("compensated", False):
            raise ValueError("HotPP compensated setting changed; recreate the provider")
        weights = (eager_model_fingerprint(self.model) if self._checkpoint_model_sha256 is None
                   else {"artifact_sha256": self._checkpoint_model_sha256})
        return {"weights": weights, "cutoff": self.cutoff,
                "runtime_properties": self.runtime_properties,
                "neighbors": neighbor_identity(self.neighbor_list),
                **self._checkpoint_inference_options}

    def _validate_state(self, state):
        if state.N < 1 or state.r.shape != (state.N, 3) or state.box.shape != (3, 3):
            raise ValueError("Expected nonempty (N,3) positions and row-vector (3,3) cell")
        current_device = torch.cuda.current_device()
        for value in (state.r, state.box, state.atomic_number):
            if not isinstance(value, cp.ndarray) or value.device.id != current_device:
                raise ValueError("PyDyn state and HotPP model must share one CUDA device")
        if state.atomic_number.shape != (state.N,):
            raise ValueError("Atomic numbers must have shape (N,)")
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("Optimized HotPP requires PyDyn FP64 geometry storage")
        if state.atomic_number.dtype.kind not in "iu":
            raise ValueError("Atomic numbers must have an integer dtype")
        invalid = (~cp.isfinite(state.r).all()) | (~cp.isfinite(state.box).all())
        if bool(invalid):
            raise ValueError("Geometry must be finite")

    def need_compute(self, state, context, properties):
        self._validate_properties(properties)
        return not (self.cache_matches(state, context)
                    and all(p in self.results for p in properties))

    def cache_parameter_key(self):
        return (id(self.model), id(self.runtime), self.cutoff,
                neighbor_parameter_key(self.neighbor_list), self.runtime_properties)

    def _validate_properties(self, properties):
        if getattr(self, "_checkpoint_inference_options", {}).get("backend") == "native_cuda":
            self._check_native_options()
        if set(properties) - set(self.runtime_properties):
            raise ValueError(
                "Requested properties were not captured; construct a provider with "
                f"runtime_properties including {properties}"
            )

    def _build_static_inputs(self, state):
        return {
            "atomic_number": self.cupy_to_torch(
                state.atomic_number, dtype=torch.int64
            ),
            "n_atoms": torch.tensor([state.N], dtype=torch.long, device="cuda"),
            "batch": torch.zeros(state.N, dtype=torch.long, device="cuda"),
            "scaling": torch.eye(
                3, dtype=self.model_dtype, device="cuda"
            ).view(1, 3, 3),
        }

    def _build_input(self, state):
        if getattr(self.neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        types_changed = (
            self._static_numbers is None
            or not bool(cp.array_equal(state.atomic_number, self._static_numbers))
        )
        if self._static_inputs is None or types_changed:
            self._static_inputs = self._build_static_inputs(state)
            self._static_numbers = state.atomic_number.copy()
            # Native replay copies species on every call. Torch graph replay
            # instead captures static species and needs a new graph here.
            if getattr(self.runtime, "backend", None) != "native_cuda" and self.runtime.graph is not None:
                self.runtime.graph = None
                self.runtime.key = None
                self.runtime.capacity = 0
        idx_i, idx_j, offset = self.neighbor_list.find_neighbor(state)
        return {
            **self._static_inputs,
            # Staged HotPP inputs cast directly into persistent graph buffers;
            # DLPack views avoid transient int64/float32 allocations here.
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_torch(state.r),
            "offset": self.cupy_to_torch(offset),
        }

    def compute(self, state, context, properties=None):
        properties = self.resolve_properties(properties)
        if not self.need_compute(state, context, properties):
            return
        self._evaluate(state, publish_snapshot=True)

    def compute_fresh(self, state, context, properties=None):
        """Evaluate caller-updated geometry, optionally publishing an exact cache.

        With publish_fresh_cache=True, validated runtime outputs also become
        available to ordinary reads through an exact geometry snapshot.
        """
        self._validate_properties(self.resolve_properties(properties))
        self._evaluate(state, publish_snapshot=self.publish_fresh_cache)

    def _evaluate(self, state, *, publish_snapshot):
        self.state, self.results = None, {}
        self._validate_state(state)
        inputs = self._build_input(state)
        outputs = self.runtime(inputs)
        results = {}
        if POTENTIAL_ENERGY in self.runtime_properties:
            results[POTENTIAL_ENERGY] = self.torch_to_result_array(
                outputs["energy_p"][0]
            )
        if FORCES in self.runtime_properties:
            results[FORCES] = self.torch_to_result_array(outputs["forces_p"])
        if VIRIAL in self.runtime_properties:
            results[VIRIAL] = self.torch_to_result_array(outputs["virial_p"][0])
        if publish_snapshot:
            if any(not bool(cp.isfinite(value).all()) for value in results.values()):
                raise ValueError("HotPP returned nonfinite outputs")
            self.state = InputSnapshot(state, None, self.cache_state_fields,
                                       self.cache_context_fields, self.cache_parameter_key())
        self.results = results
        self.evaluation_count += 1

# Definition-time identities for the native physical-force route. Never
# bypass a customized force, conversion, validation or cache implementation.
_RESIDENT_ORIGINALS = {name: _static_method(OptimizedMiaoForceModel, name, None) for name in (
    "compute", "compute_fresh", "_evaluate", "_build_input", "_build_static_inputs", "_check_native_options",
    "_validate_properties", "_validate_state", "neighbor_request", "cache_parameter_key",
    "need_compute", "cache_matches", "resolve_properties", "invalidate_results",
    "begin_batch", "end_batch", "cupy_to_torch", "torch_to_result_array",
)}
