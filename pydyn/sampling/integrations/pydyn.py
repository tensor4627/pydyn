"""PLUMED-style additive bridge; no bias/history concepts in the MD core."""
from __future__ import annotations

import math
import cupy as cp
import torch

from pydyn.plugins import ForcePlugin
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.ml import cupy_to_torch, torch_to_cupy
from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.dynamics.ensembles.nvt import NVTNoseHoover, NVTBerendsen
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.constraints import RemoveCOMMomentum
from pydyn.neighbors.shared import NeighborView

from pydyn.sampling.runtime import BiasRuntime, SamplingConfig
from ._geometry import geometry_matches


class PyGASForceModel(ForcePlugin):
    """Register with register_plugin(PyGASForceModel); also pass in Simulation.hooks.

    A provider instance belongs to one Simulation. All forces are additions, not
    replacements. The same object must be used by BiasedForceEvaluator and hooks.
    """
    name = "pygas"
    version = "1.0"
    description = "Explicit-state pyGAS TorchScript/AOTI bias"
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]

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
        evaluator = sim.ensemble.force_evaluator
        if not isinstance(evaluator, BiasedForceEvaluator) or evaluator.bias is not self:
            raise ValueError("ensemble must use BiasedForceEvaluator with this same bias instance")
        if self not in sim.hooks or sum(isinstance(hook, PyGASForceModel) for hook in sim.hooks) != 1:
            raise ValueError("Exactly one pyGAS runtime per simulation is supported")
        for op, _ in sim.ensemble.op_list:
            if hasattr(op, "force_evaluator") and op.force_evaluator is not evaluator:
                raise ValueError("Every force-consuming operator must use the biased evaluator")
        if self._sim is not None and self._sim is not sim:
            raise ValueError("A pyGAS runtime cannot be shared between simulations")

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
        self._set_results(evaluation.values)
        self._remember_geometry(state)
        return evaluation

    def compute(self, state, context, properties=None):
        if self._sim is None or self._failed:
            raise RuntimeError("Initialize a hooked Simulation before requesting bias properties")
        if state is not self._sim.state:
            raise ValueError("Use BiasRuntime.evaluate for independent frozen-geometry probes")
        if self._dirty:
            self._pending = self._evaluate(state, self._sim.step_count + 1)
            self._dirty = False
        else:
            self._assert_geometry(state)
        requested = self.implemented_properties if properties is None else properties
        if set(requested).difference(self.implemented_properties):
            raise ValueError("pyGAS provides only additive energy, forces and virial")


class BiasedForceEvaluator:
    """Decorator, not a replacement for ForceRegistry or its physical providers."""

    def __init__(self, base_evaluator, bias: PyGASForceModel):
        if not isinstance(base_evaluator, ForceEvaluator):
            raise TypeError("Use a PyDyn ForceEvaluator; compose multiple biases inside one pyGAS model")
        self._providers = tuple(base_evaluator.registry.group_by_model(bias.implemented_properties))
        if any(not isinstance(model, ForceModel) for model in self._providers):
            raise TypeError("The bridge requires ForceModel physical providers with standard cache fields")
        self.base = base_evaluator
        self.bias = bias
        self.results = {}

    def validate_properties(self, properties):
        self.base.validate_properties(properties)

    def invalidate(self, fields=None, *, state=None, context=None):
        self.base.invalidate(fields, state=state, context=context)
        self.results = {}

    def begin_batch(self):
        self.base.begin_batch()

    def end_batch(self):
        self.base.end_batch()

    def compute(self, state, context, properties=None):
        if self.bias._dirty:
            # Use the current invalidation protocol, including provider metadata
            # bindings. Neighbor safety remains owned by each physical provider.
            self.base.invalidate({"r", "box"}, state=state, context=context)
        physical = self.base.compute(state, context, properties=properties)
        requested = list(physical) if properties is None else list(properties)
        additions = [name for name in requested if name in self.bias.implemented_properties]
        if additions:
            self.bias.compute(state, context, properties=additions)
        # Never += into an array owned by the physical model's cache.
        self.results = {name: physical[name] + self.bias.results[name] if name in additions
                        else physical[name] for name in requested}
        return self.results


_RESIDENT_ORIGINALS = {name: getattr(PyGASForceModel, name) for name in
    ('before_step', 'after_step', 'geometry_changed', 'compute', '_evaluate',
     '_inputs', '_check_geometry', '_assert_geometry', '_set_results')}


# Register only when this optional backend is explicitly imported.
from . import _execution  # noqa: E402,F401
