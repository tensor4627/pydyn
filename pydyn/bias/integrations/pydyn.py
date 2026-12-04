"""Stateful bias force providers composed through ordinary force routing."""
from __future__ import annotations

import math
import cupy as cp
import torch

from pydyn.plugins import ForcePlugin
from pydyn.dynamics.hooks import SimulationHook
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry, _EXECUTION_ORIGINALS as _BASE_EVALUATOR_ORIGINALS
from pydyn.forces.composite import LinearCombinationForceModel
from pydyn.forces.ml import cupy_to_torch, torch_to_cupy
from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.dynamics.ensembles.nvt import NVTNoseHoover, NVTBerendsen
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.constraints import RemoveCOMMomentum
from pydyn.neighbors.shared import NeighborView

from pydyn.bias.runtime import BiasRuntime, SamplingConfig
from ._geometry import geometry_matches


class PyGASForceModel(ForcePlugin, SimulationHook):
    """Register with register_plugin(PyGASForceModel); also pass in Simulation.hooks.

    A provider instance belongs to one Simulation. Include it in a
    LinearCombinationForceModel and register the same instance in hooks.
    """
    name = "pygas"
    version = "1.0"
    description = "Explicit-state pyGAS TorchScript/AOTI bias"
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()
    geometry_only = True

    def __init__(self, artifact, config: SamplingConfig, neighbor_list, *, device="cuda", log_dir=None,
                 debug_neighbor_checks=False):
        super().__init__()
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The PyDyn bridge requires real CuPy/PyTorch CUDA")
        self.runtime = BiasRuntime(artifact, config, device=device, log_dir=log_dir)
        self.neighbor_list = neighbor_list
        if type(debug_neighbor_checks) is not bool:
            raise TypeError('debug_neighbor_checks must be bool')
        self.debug_neighbor_checks = debug_neighbor_checks
        self._expected_numbers = None
        self._checked_inputs = False
        cutoff = getattr(neighbor_list, "rc", getattr(neighbor_list, "cutoff", None))
        if cutoff is None or not math.isclose(float(cutoff), config.neighbor_rc, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Sampling neighbor cutoff must equal the declared neighbor_rc")
        self._sim = None
        self._active = False
        self._dirty = False
        self._pending = None
        self._geometry = None
        self._restore_p = None
        self._failed = False
        self._packet_step = -1
        self._owned_evaluators = ()

    def validate(self, sim=None):
        if sim is None:
            return True  # ForcePlugin factory validation precedes Simulation binding.
        if type(sim.ensemble) not in (VelocityVerlet, NVTNoseHoover, NVTBerendsen, MTTKNPT):
            raise TypeError("pyGAS v1 supports the built-in non-spin NVE/NVT/MTTK NPT ensembles")
        if not math.isfinite(sim.dt) or sim.dt <= 0:
            raise ValueError("pyGAS requires a finite positive constant timestep")
        if sim.updaters:
            raise ValueError("Biased dynamics does not yet support embedded state updaters")
        if any(type(item) is not RemoveCOMMomentum for item in sim.context.constraints):
            raise TypeError("Only momentum-only RemoveCOMMomentum constraints are supported")
        if sum(hook is self for hook in sim.hooks) != 1:
            raise ValueError("Register this bias instance exactly once in Simulation.hooks")
        evaluators = []
        for op, _ in sim.ensemble.op_list:
            evaluator = getattr(op, "force_evaluator", None)
            properties = tuple(prop for prop in getattr(op, "required_properties", ())
                               if prop in self.implemented_properties)
            if not properties:
                continue
            if not isinstance(evaluator, ForceEvaluator) or any(
                    not _contains_provider(evaluator.registry.model_for(prop), self)
                    for prop in properties):
                raise ValueError("Every force-consuming operator must route through this bias provider")
            if not any(item is evaluator for item in evaluators):
                evaluators.append(evaluator)
        if not evaluators:
            raise ValueError("No operator consumes this bias provider")
        self._owned_evaluators = tuple(evaluators)
        if self._sim is not None and self._sim is not sim:
            raise ValueError("A pyGAS runtime cannot be shared between simulations")

    def force_evaluators(self):
        """Evaluators actually bound to this trajectory's bias lifecycle."""
        return self._owned_evaluators

    def state_dict(self, state, conditions):
        """Snapshot a committed old-history packet without evaluating or depositing."""
        if (self._sim is None or state is not self._sim.state or self._failed
                or self._active or self._pending is not None
                or self.runtime.last_step != self._sim.step_count):
            raise RuntimeError("Bias checkpoint requires a complete successful MD boundary")
        self._assert_geometry(state)
        def portable(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().numpy().copy()
            if isinstance(value, dict):
                return {key: portable(item) for key, item in value.items()}
            return value
        return portable(self.runtime.state_dict())

    def load_state_dict(self, payload, state, conditions):
        """Restore a fresh provider; Simulation initialization binds its clock."""
        if self._sim is not None or self._failed or self.runtime.last_step != -1:
            raise ValueError("Bias restore requires a fresh configured provider")
        from pydyn.checkpoint import copy_payload
        import numpy as np
        def tensors(value):
            if isinstance(value, np.ndarray):
                return torch.from_numpy(value.copy())
            if isinstance(value, dict):
                return {key: tensors(item) for key, item in value.items()}
            return value
        self._check_geometry(state)
        self.runtime.load_state_dict(tensors(copy_payload(payload)))
        self._restore_p = state.p.copy()

    def cache_parameter_key(self):
        # A completed force packet precedes that step's history deposition.
        # Preserve it for the next first kick; geometry notification advances
        # the packet generation even when coordinates remain exactly equal.
        return (self.runtime.fingerprint, vars(self.runtime.config), self._packet_step)

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.runtime.config.neighbor_rc, "full", image_mode="minimum",
                               max_neighbors=self.runtime.config.max_neighbors)

    def on_initialize(self, sim):
        self.validate(sim)
        self._sim = sim
        self._dt = sim.dt
        if self._restore_p is not None:
            # RemoveCOMMomentum during setup must not alter a saved full-step momentum.
            sim.state.p = self._restore_p.copy()
            self._restore_p = None
        self._check_geometry(sim.state)
        if self.runtime.last_step >= 0:
            if sim.step_count != self.runtime.last_step:
                raise ValueError("MD and sampling checkpoint steps differ")
            self._packet_step = self.runtime.last_step
            self._set_results(self.runtime.current)
            self._remember_geometry(sim.state)
        else:
            if sim.step_count != 0:
                raise ValueError("A nonzero start step needs a complete sampling checkpoint")
            evaluation = self._evaluate(sim.state, step=0)
            self.runtime.commit(evaluation)

    def before_step(self, sim):
        if self._failed:
            raise RuntimeError("Failed bias runtime cannot continue; restore a complete checkpoint")
        if sim.step_count != self.runtime.last_step:
            raise ValueError("MD and sampling clocks diverged")
        if sim.dt != getattr(self, "_dt", sim.dt):
            raise ValueError("Changing timestep during biased MD is unsupported")
        self._dt = sim.dt
        self._assert_geometry(sim.state)
        self._active, self._dirty, self._pending = True, False, None

    def geometry_changed(self, state, context, fields):
        if not self._active:
            raise RuntimeError("Geometry notification outside an active integration step")
        if self._pending is not None:
            raise RuntimeError("Multiple force/geometry stages in one MD step are unsupported")
        # Coalesce PositionOp + BoxOp. Do not evaluate an intermediate NPT box.
        self._dirty = True
        self._packet_step = self._sim.step_count + 1

    def after_step(self, sim):
        if self._pending is None or self._dirty:
            raise RuntimeError("No final-geometry bias evaluation was produced for this step")
        self._assert_geometry(sim.state)
        if self._pending.step != sim.step_count:
            raise ValueError("Candidate bias step differs from the completed MD step")
        self.runtime.commit(self._pending)
        self._active, self._pending = False, None

    def on_error(self, sim, error):
        self._pending = None
        self._active = False
        self._failed = True

    def on_finalize(self, sim):
        pass  # Log files are opened/closed at committed events, not held by the engine.

    def _check_geometry(self, state, *, checked_neighbors=False):
        cfg = self.runtime.config
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("PyDyn sampling geometry must be float64")
        if state.r.device.id != torch.cuda.current_device() or state.r.device.id != self.runtime.state[next(iter(self.runtime.state))].device.index:
            raise ValueError("CuPy state and pyGAS runtime must use the same current CUDA device")
        if self._expected_numbers is None:
            self._expected_numbers = cp.asarray(cfg.atomic_numbers, dtype=cp.int64)
        if state.N != len(cfg.atomic_numbers) or not bool(cp.array_equal(state.atomic_number, self._expected_numbers)):
            raise ValueError("Atom count/order/species differs from SamplingConfig")
        if checked_neighbors:
            return  # The exact built-in view checks current PBC/cell/images below.
        if not bool(cp.all(cp.asarray(state.pbc))) or cp.asarray(state.pbc).shape != (3,):
            raise ValueError("pyGAS ABI v1 bridge requires full three-dimensional PBC")
        box = state.box
        if box.shape != (3, 3) or not bool(cp.isfinite(box).all()):
            raise ValueError("Invalid periodic cell")
        volume = float(cp.linalg.det(box))
        areas = cp.linalg.norm(cp.cross(box[[1, 2, 0]], box[[2, 0, 1]]), axis=1)
        if volume <= 0 or bool(cp.any(areas <= 0)) or bool(cp.any(volume / areas <= 2 * cfg.neighbor_rc)):
            raise ValueError("ABI v1 requires a right-handed cell with all heights > 2 * neighbor_rc")

    def _remember_geometry(self, state):
        self._geometry = (state.r.copy(), state.box.copy())

    def _assert_geometry(self, state):
        if not geometry_matches(state, self._geometry):
            raise ValueError("Geometry changed without a supported integration notification")

    def _inputs(self, state):
        self._checked_inputs = False
        checked = (not self.debug_neighbor_checks and type(self.neighbor_list) is NeighborView
                   and self.neighbor_list._request == self.neighbor_request())
        self._check_geometry(state, checked_neighbors=checked)
        # The existing native neighbor kernel uses CUDA's default stream. Isolate
        # that boundary; DLPack handles Torch/CuPy ownership for all other transfers.
        cp.cuda.get_current_stream().synchronize()
        with cp.cuda.Stream.null:
            if checked:
                pairs = (self.neighbor_list.find_masked_pairs(state)
                         if getattr(self.runtime, 'neighbor_protocol', 'pairs_v1') == 'masked_pairs_v1'
                         else self.neighbor_list.find_minimum_pairs(state))
            else:
                idx_i, idx_j, offsets = self.neighbor_list.find_neighbor(state)
        cp.cuda.Stream.null.synchronize()
        if checked:
            self._checked_inputs = True
            if getattr(self.runtime, 'neighbor_protocol', 'pairs_v1') == 'masked_pairs_v1':
                return (cupy_to_torch(state.r), cupy_to_torch(state.box),
                        *(cupy_to_torch(a) for a in pairs))
            return cupy_to_torch(state.r), cupy_to_torch(state.box), cupy_to_torch(pairs)
        if getattr(self.runtime, 'neighbor_protocol', 'pairs_v1') == 'masked_pairs_v1':
            raise ValueError('masked_pairs_v1 requires the checked shared neighbor view')
        edges = torch.stack((cupy_to_torch(idx_i), cupy_to_torch(idx_j)), dim=1).to(torch.int64)
        pos = cupy_to_torch(state.r)
        cell = cupy_to_torch(state.box)
        if edges.numel():
            # Canonical ordering makes replay independent of atomic cell-list insertion order.
            order = torch.argsort(edges[:, 0] * state.N + edges[:, 1])
            edges = edges[order]
            if bool((edges[1:] == edges[:-1]).all(dim=1).any()):
                raise ValueError("Duplicate/multiple-image edges are not representable by ABI v1")
            delta = pos[edges[:, 1]] - pos[edges[:, 0]]
            inv = torch.linalg.inv(cell)
            shifts = torch.round(cupy_to_torch(offsets).to(torch.float64)[order] @ inv)
            selected = torch.round(delta @ inv)
            if not torch.equal(shifts, -selected):
                raise ValueError("Neighbor images differ from pyGAS minimum-image convention")
        return pos, cell, edges

    def _set_results(self, values):
        device = values["virial"].device
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        virial_order = getattr(self, "_virial_order", None)
        if (virial_order is None or virial_order.device != device
                or getattr(self, "_virial_order_stream", None) != stream):
            virial_order = torch.tensor([0, 3, 4, 6, 1, 5, 7, 8, 2], device=device)
            self._virial_order = virial_order
            self._virial_order_stream = stream
        from ._outputs import grouped_outputs
        virial = values["virial"][virial_order].reshape(3, 3)
        shared = grouped_outputs((values["bias"], values["forces"], virial))
        if shared is not None:
            self.results = dict(zip((POTENTIAL_ENERGY, FORCES, VIRIAL), shared))
            return
        self.results = {POTENTIAL_ENERGY: torch_to_cupy(values["bias"]),
                        FORCES: torch_to_cupy(values["forces"]),
                        VIRIAL: torch_to_cupy(virial)}

    def _evaluate(self, state, step):
        inputs = self._inputs(state)
        evaluate = self.runtime._evaluate_prevalidated if self._checked_inputs else self.runtime.evaluate
        if getattr(self.runtime, 'neighbor_protocol', 'pairs_v1') == 'masked_pairs_v1':
            evaluate = (self.runtime._evaluate_masked_prevalidated if self._checked_inputs
                        else self.runtime.evaluate_masked)
        evaluation = evaluate(*inputs, step=step)
        self._packet_step = step
        self._set_results(evaluation.values)
        self._remember_geometry(state)
        return evaluation

    def compute(self, state, context, properties=None):
        requested = self.resolve_properties(properties)
        if set(requested).difference(self.implemented_properties):
            raise ValueError("pyGAS provides only additive energy, forces and virial")
        if self._sim is None or self._failed:
            raise RuntimeError("Initialize a hooked Simulation before requesting bias properties")
        if state is not self._sim.state:
            raise ValueError("Use BiasRuntime.evaluate for independent frozen-geometry probes")
        if not requested:
            return
        if self._dirty:
            self._pending = self._evaluate(state, self._sim.step_count + 1)
            self._dirty = False
        else:
            self._assert_geometry(state)
            self._check_geometry(state)
            if any(prop not in self.results for prop in requested):
                # Full result invalidation must not repeat an evaluation or
                # commit history. Re-publish the current pending/committed packet.
                values = self._pending.values if self._pending is not None else self.runtime.current
                self._set_results(values)


def _contains_provider(provider, target):
    if provider is target:
        return True
    return (isinstance(provider, LinearCombinationForceModel)
            and any(_contains_provider(child, target) for child in provider.components.values()))


class _RoutedForceModel(ForceModel):
    """Preserve a legacy physical registry's per-property routing."""
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]

    def __init__(self, evaluator):
        super().__init__()
        self.evaluator = evaluator
        self._refresh_routing()

    def _refresh_routing(self):
        # The legacy registry is mutable outside prepared execution. Its
        # supported properties and dependencies must describe current routes.
        evaluator = self.evaluator
        available = []
        for prop in (POTENTIAL_ENERGY, FORCES, VIRIAL):
            try:
                model = evaluator.registry.model_for(prop)
            except KeyError:
                continue
            declared = ForceRegistry._declared_properties(model)
            if (prop in evaluator.registry._providers or declared is None
                    or prop in declared):
                available.append(prop)
        self.implemented_properties = available
        self._providers = tuple(evaluator.registry.group_by_model(self.implemented_properties))
        if any(not isinstance(model, ForceModel) for model in self._providers):
            raise TypeError("The bridge requires ForceModel physical providers")
        # A provider may deliberately disable reuse through its cache policy.
        # Unknown overrides cannot be certified by the outer packet snapshot.
        opaque_cache = any(
            getattr(getattr(model, method), "__func__", getattr(model, method))
            is not getattr(ForceModel, method)
            for model in self._providers
            for method in ("cache_matches", "need_compute", "begin_compute")
        )
        for attribute in ("cache_state_fields", "cache_context_fields"):
            fields = [getattr(model, attribute, None) for model in self._providers]
            setattr(self, attribute, None if opaque_cache or any(item is None for item in fields)
                    else frozenset().union(*fields))
        self.geometry_only = all(getattr(model, "geometry_only", False) for model in self._providers)

    def cache_parameter_key(self):
        return tuple((prop, id(self.evaluator.registry.model_for(prop)),
                      self.evaluator.registry.model_for(prop).cache_parameter_key())
                     for prop in self.implemented_properties)

    def compute(self, state, context, properties=None):
        self.results = dict(self.evaluator.compute(
            state, context, self.resolve_properties(properties)))

    def invalidate_results(self):
        super().invalidate_results()
        self.evaluator.invalidate()

    def begin_batch(self):
        self.evaluator.begin_batch()

    def end_batch(self):
        self.evaluator.end_batch()


class BiasedForceEvaluator(ForceEvaluator):
    """Compatibility constructor for ordinary weighted force composition.

    New code can pass physical and bias providers directly to
    LinearCombinationForceModel, then use ForceEvaluator.from_model().
    """

    def __init__(self, base_evaluator, bias: PyGASForceModel):
        if not isinstance(base_evaluator, ForceEvaluator):
            raise TypeError("Use a PyDyn ForceEvaluator")
        physical = _RoutedForceModel(base_evaluator)
        combined = LinearCombinationForceModel({"physical": physical, "bias": bias})
        # Retain explicitly routed non-additive properties and declared default
        # properties. E/F/virial alone belong to the linear combination.
        registry = ForceRegistry(default_model=combined)
        default = base_evaluator.registry.default_model
        extras = set(base_evaluator.registry._providers)
        extras.update(ForceRegistry._declared_properties(default) or () if default is not None else ())
        for prop in extras.difference(bias.implemented_properties):
            registry.register(prop, base_evaluator.registry.model_for(prop))
        super().__init__(registry)
        self.base = base_evaluator
        self.bias = bias
        self._providers = physical._providers

    def _compute(self, state, context, properties, *, fresh):
        model = self.registry.default_model
        if type(model) is LinearCombinationForceModel:
            physical = model.components.get("physical")
            if type(physical) is _RoutedForceModel and physical.evaluator is self.base:
                physical._refresh_routing()
                self._providers = physical._providers
                available = set(physical.implemented_properties)
                for child in model.components.values():
                    declared = ForceRegistry._declared_properties(child)
                    if declared is not None:
                        available.intersection_update(declared)
                model.implemented_properties = [prop for prop in (POTENTIAL_ENERGY, FORCES, VIRIAL)
                                                if prop in available]
                model.cache_state_fields = model._merge_dependencies("cache_state_fields")
                model.cache_context_fields = model._merge_dependencies("cache_context_fields")
                model.geometry_only = all(getattr(child, "geometry_only", False)
                                          for child in model.components.values())
        return super()._compute(state, context, properties, fresh=fresh)

    def begin_batch(self):
        # The legacy base registry can also route non-additive properties to
        # the same physical provider; notify those shared providers only once.
        self.base.begin_batch()

    def end_batch(self):
        self.base.end_batch()


_ROUTED_ORIGINALS = {name: getattr(_RoutedForceModel, name) for name in
    ('_refresh_routing', 'compute', 'cache_parameter_key', 'invalidate_results', 'begin_batch', 'end_batch')}


_LEGACY_EVALUATOR_ORIGINALS = dict(_BASE_EVALUATOR_ORIGINALS,
    _compute=BiasedForceEvaluator._compute, begin_batch=BiasedForceEvaluator.begin_batch, end_batch=BiasedForceEvaluator.end_batch)


_RESIDENT_ORIGINALS = {name: getattr(PyGASForceModel, name) for name in
    ('validate', 'on_initialize', 'before_step', 'after_step',
     'force_evaluators', 'state_dict', 'load_state_dict', 'cache_parameter_key', 'invalidate_results',
     'geometry_changed', 'compute', '_evaluate',
     '_inputs', '_check_geometry', '_assert_geometry', '_set_results')}


# Error hooks run at the checked failure boundary, rather than in native MD.
# Their identity remains frozen even though overrides do not block preparation.
_BIAS_SIGNATURE_METHODS = (*_RESIDENT_ORIGINALS, 'on_error')


# Register only when this optional backend is explicitly imported.
from . import _execution  # noqa: E402,F401
