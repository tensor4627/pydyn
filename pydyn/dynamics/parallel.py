"""Lockstep ordinary operators with one disconnected NEP force batch."""
from __future__ import annotations

import math
import operator

import cupy as cp

from ._execution_adapters import parallel_binding
from .driver import Simulation, _PARALLEL_ORIGINALS
from .ensembles.base import _ENSEMBLE_STEP, _apply_operator
from .ensembles.verlet import VelocityVerlet
from .ensembles.nvt import NVTNoseHoover, NVTBerendsen
from ..forces.composite import LinearCombinationForceModel
from ..forces.planning import compile_force_plan, plan_signature


def _contains(provider, target):
    return provider is target or (type(provider) is LinearCombinationForceModel
        and any(_contains(child, target) for child in provider.components.values()))


class ParallelSimulation:
    """Run independent NVE/NVT simulations with a shared NEPBatch.

    Operators, conditions, hooks, observers and checkpoints stay
    trajectory-local. NEP is batched at force barriers. Partial failures lock
    the group.
    """

    def __init__(self, simulations, force_batch):
        self.simulations = tuple(simulations)
        self.force_batch = force_batch
        self._failed = False
        self._signature = None
        self._signature = self._validate()
        self._plans = tuple(compile_force_plan(s.ensemble.op_list) for s in self.simulations)

    def _structure(self):
        return tuple((id(s), id(s.state), id(s.ensemble), s.dt,
            plan_signature(s.ensemble.op_list), tuple(id(h) for h in s.hooks)) for s in self.simulations)

    def _validate(self, *, geometry=True):
        sims, batch = self.simulations, self.force_batch
        if self._failed or any(s._failed for s in sims):
            raise RuntimeError("Failed parallel trajectory requires fresh checkpoint restoration")
        if not sims or len(sims) != len(batch.models):
            raise ValueError("One Simulation is required per NEPBatch replica")
        if len({id(s) for s in sims}) != len(sims) or len({id(s.ensemble) for s in sims}) != len(sims):
            raise ValueError("Parallel trajectories need distinct simulations and ensembles")
        structure = None
        if self._signature is not None:
            structure = self._structure()
            if structure != self._signature[0]:
                raise RuntimeError("Parallel structure changed; create a new ParallelSimulation")
        layout = None
        spans = []
        owners = {}
        bindings = []
        for sim, model, state in zip(sims, batch.models, batch.states):
            if type(sim) is not Simulation or sim.state is not state or model.bound_state is not state:
                raise TypeError("ParallelSimulation requires ordinary Simulations in NEPBatch state order")
            if any(name in vars(sim) or getattr(getattr(sim, name), '__func__', None) is not method
                   for name, method in _PARALLEL_ORIGINALS.items()):
                raise TypeError("Overridden simulation lifecycle requires ordinary execution")
            if type(sim.ensemble) not in (VelocityVerlet, NVTNoseHoover, NVTBerendsen):
                raise TypeError("ParallelSimulation supports built-in fixed-cell NVE/NVT ensembles")
            if getattr(sim.ensemble.step, "__func__", None) is not _ENSEMBLE_STEP:
                raise TypeError("Overridden ensemble steps require ordinary execution")
            if sim._execution_plan is not None or sim.updaters:
                raise ValueError("Parallel trajectories require unprepared execution without updaters")
            if not math.isfinite(sim.dt) or sim.dt <= 0:
                raise ValueError("Parallel timesteps must be finite and positive")
            current = (sim.dt, tuple((type(op), ts) for op, ts in sim.ensemble.op_list))
            if layout is not None and current != layout:
                raise ValueError("Parallel trajectories need matching operator layouts and timesteps")
            layout = current
            for op, _ in sim.ensemble.op_list:
                properties = getattr(op, "required_properties", ())
                if not properties:
                    continue
                evaluator = getattr(op, "force_evaluator", None)
                binding = parallel_binding(evaluator)
                if binding is None:
                    physical = evaluator
                else:
                    physical, hook, runtime = binding
                    if (evaluator is not sim.ensemble.force_evaluator
                            or sum(item is hook for item in sim.hooks) != 1):
                        raise ValueError("Attach the replica's biased evaluator hook exactly once")
                    if any(owners.setdefault(id(item), sim) is not sim for item in (hook, runtime)):
                        raise ValueError("Parallel replicas require independent sampling hooks and runtimes")
                    bindings.append((id(evaluator), id(physical), id(hook), id(runtime)))
                registry = getattr(physical, "registry", None)
                if registry is None or any(not _contains(registry.model_for(prop), model)
                                           for prop in properties):
                    raise ValueError("Every force operator must route through its own NEPBatch replica")
            for array in (state.r, state.p):
                if (not isinstance(array, cp.ndarray) or array.shape != (state.N, 3)
                        or array.dtype != cp.float64 or not array.flags.c_contiguous
                        or array.device.id != batch.device):
                    raise ValueError("Parallel states require contiguous FP64 coordinates and momenta")
                span = (array.data.ptr, array.data.ptr + array.nbytes)
                if any(span[0] < end and start < span[1] for start, end, _ in spans):
                    raise ValueError("Parallel coordinates/momenta must not overlap")
                spans.append((*span, sim))
            for _, extension in state.iter_extensions():
                for array in vars(extension).values():
                    if not isinstance(array, cp.ndarray) or not array.size:
                        continue
                    lower = sum(min(0, (n - 1) * stride) for n, stride in zip(array.shape, array.strides))
                    upper = array.itemsize + sum(max(0, (n - 1) * stride)
                                                for n, stride in zip(array.shape, array.strides))
                    span = (array.data.ptr + lower, array.data.ptr + upper)
                    if any(owner is not sim and span[0] < end and start < span[1]
                           for start, end, owner in spans):
                        raise ValueError("Parallel extension storage must not overlap across replicas")
                    spans.append((*span, sim))
        clocks = {(sim.step_count, sim.time) for sim in sims}
        if len(clocks) != 1:
            raise ValueError("Parallel trajectories must start at the same completed step and time")
        signature = (self._structure() if structure is None else structure, tuple(bindings))
        if self._signature is not None and signature != self._signature:
            raise RuntimeError("Parallel evaluator routes changed; create a new ParallelSimulation")
        if geometry:
            batch._validate_states()
        return signature

    def initialize(self):
        self._validate()
        try:
            for sim in self.simulations:
                sim.initialize()
            self._validate()
        except BaseException as error:
            self._lock(error)
            raise

    def _lock(self, error):
        self._failed = True
        try:
            self.force_batch.invalidate()
        except BaseException:
            pass
        for sim in self.simulations:
            try:
                sim._hook_error(error)
                sim.invalidate_caches()
            except BaseException:
                pass  # Preserve the triggering failure and still lock every member.
            finally:
                sim._failed = True

    def step(self):
        self._validate()
        try:
            if any(not sim._initialized for sim in self.simulations):
                self.initialize()
            conditions = [sim._begin_step() for sim in self.simulations]
            self._validate(geometry=False)
            for index in range(len(self.simulations[0].ensemble.op_list)):
                if any(getattr(sim.ensemble.op_list[index][0], "required_properties", ())
                       for sim in self.simulations):
                    self.force_batch.compute()
                for sim, context, plan in zip(self.simulations, conditions, self._plans):
                    op, coefficient = sim.ensemble.op_list[index]
                    _apply_operator(op, plan[index], sim.state, context, sim.dt * coefficient, sim.hooks)
                self._validate(geometry=False)
            for sim, context in zip(self.simulations, conditions):
                for constraint in context.constraints:
                    constraint.apply(sim.state, context)
            for sim, context in zip(self.simulations, conditions):
                sim._finish_step(context)
            self._validate()
        except BaseException as error:
            self._lock(error)
            raise

    def run(self, nsteps):
        if isinstance(nsteps, bool):
            raise TypeError("nsteps must be an integer")
        nsteps = operator.index(nsteps)
        if nsteps < 0:
            raise ValueError("nsteps must be nonnegative")
        self._validate()
        for _ in range(nsteps):
            self.step()

    def finalize(self):
        error = None
        for sim in self.simulations:
            try:
                sim.finalize()
            except BaseException as current:
                if error is None:
                    error = current
        if error is not None:
            raise error
