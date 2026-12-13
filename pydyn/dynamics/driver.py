"""Molecular dynamics simulation driver.
分子动力学模拟驱动程序。

This module provides the main Simulation class for running MD simulations
with configurable ensembles, initializers, and observers.
"""

from typing import List, Optional, Any
import inspect
import time

from .._driver_checkpoint import CheckpointDriver
from ..forces.cache import normalize_fields
from ..forces.ownership import component_evaluators, distinct_evaluators

from ..observers import (
    CallbackObserver,
    due_observers,
    finalize_observers,
    initialize_observers,
    notify_observer,
    notify_observers,
)
from ..protocols import (
    EnsembleLike,
    InitializerLike,
    ObserverCallable,
    UpdaterLike,
)


class Simulation(CheckpointDriver):
    """Main simulation driver for molecular dynamics.
    分子动力学模拟的主驱动程序。

    Coordinates the simulation state, ensemble propagation, initialization,
    constraints, and observation throughout a trajectory.

    Attributes:
        state: Simulation state containing atomic positions, momenta, etc.
            / 包含原子位置、动量等的模拟状态。
        context: Simulation context with thermodynamic parameters.
            / 包含热力学参数的模拟环境。
        ensemble: Ensemble (NVE, NVT, NPT, etc.) for propagation.
            / 用于传播的系综（NVE、NVT、NPT 等）。
        dt: Timestep in picoseconds. / 时间步长（皮秒）。
        initializer: List of velocity/configuration initializers.
            / 速度/配置初始化程序的列表。
        observers: List of trajectory observers. / 轨迹观察者列表。
        time: Elapsed simulation time in picoseconds. / 已运行的模拟时间（皮秒）。
        step_count: Number of simulation steps completed.
            / 已完成的模拟步数。
    """

    def __init__(
        self,
        state: Any,
        context: Any,
        dt: float,
        initializer: List[InitializerLike],
        ensemble: EnsembleLike,
        observers: Optional[List[ObserverCallable]] = None,
        updaters: Optional[List[UpdaterLike]] = None,
        hooks: Optional[List[Any]] = None,
    ) -> None:
        """Initialize a molecular dynamics simulation.
        初始化分子动力学模拟。

        Args:
            state: State object with atomic positions and momenta.
                / 包含原子位置和动量的状态对象。
            context: SimulationContext with target thermodynamic conditions.
                / 带有目标热力学条件的 SimulationContext。
            dt: Timestep in picoseconds. / 时间步长（皮秒）。
            initializer: List of initializer objects. / 初始化程序对象列表。
            ensemble: Ensemble object for propagating dynamics.
                / 用于传播动力学的系综对象。
            observers: Optional list of observer objects to track trajectory.
                / 用于跟踪轨迹的观察者对象的可选列表。
            updaters: Optional state updaters run after each completed MD step
                and before observers. / 在完成的 MD 步后、observer 前运行的
                可选状态 updater 列表。
            hooks: Optional lifecycle/geometry hooks. Commit callbacks run
                after integration and before observers.
        """
        self.state = state
        self.ensemble = ensemble
        self.context = context
        self.dt = dt
        self.initializer = initializer

        self.time: float = 0.0
        self.step_count: int = 0
        self.conditions: Any = None
        self.observers: List[ObserverCallable] = observers or []
        self.updaters: List[UpdaterLike] = list(updaters or [])
        self.hooks = list(hooks or [])
        if len({id(hook) for hook in self.hooks}) != len(self.hooks):
            raise ValueError("The same simulation hook cannot be registered twice")
        self._failed = False

        self._initialized: bool = False
        self._execution_plan = None
        self._prepared_run_depth = 0

    @staticmethod
    def _checkpoint_adapter():
        from . import checkpoint
        return checkpoint

    def attach(self, callback: ObserverCallable, interval: int = 1) -> CallbackObserver:
        """Register ``callback(sim)`` after every N completed steps.

        Callbacks run in registration order, after updaters and sampling commit.
        They are not called at step zero. Intervals use the total step count,
        including across multiple run() calls. Register before prepare(), or
        prepare again after changing callbacks. Existing observers remain valid.

        Returns the CallbackObserver registration, which can be removed from
        ``sim.observers`` before preparing again.
        """
        observer = CallbackObserver(callback, interval=interval)
        if self._initialized:
            initialize_observers((observer,), self._output_segments)
        self.observers.append(observer)
        return observer

    def _call_hooks(self, method, *args):
        plan = self._execution_plan
        bound = getattr(plan, 'hook_calls', None)
        if bound is not None and method in bound:
            for callback, checked in bound[method]:
                callback(*args)
                if checked:
                    plan.validate()
            return
        for hook in self.hooks:
            callback = getattr(hook, method, None)
            if callback is not None:
                callback(*args)
                if self._execution_plan is not None:
                    from ._execution import trusted_hook
                    if not trusted_hook(hook):
                        self._execution_plan.validate()

    def _hook_error(self, error):
        if self.hooks and not self._failed:
            self._failed = True
            for hook in self.hooks:
                callback = getattr(hook, "on_error", None)
                if callback is not None:
                    try:
                        callback(self, error)
                    except Exception:
                        pass  # Keep the original integration/commit error.

    def _resolve_conditions(self):
        """Resolve numeric thermodynamic targets at the current clock."""
        self.conditions = self.context.resolve(
            step=self.step_count,
            time=self.time,
        )
        self._conditions_clock = (self.step_count, self.time)
        return self.conditions

    def initialize(self) -> None:
        """Initialize state, extensions, hooks and observers once."""
        self._checkpoint_started = True
        if self._failed:
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        try:
            self._initialize()
        except BaseException as error:
            self._hook_error(error)
            raise

    def _initialize(self) -> None:
        """Initialize the simulation.
        初始化模拟。

        Runs all initializers, extends state with ensemble-specific variables,
        applies constraints, and initializes observers. Can be called multiple
        times safely (subsequent calls are no-ops).
        / 运行所有初始化程序，用系综特定变量扩展状态，应用约束并初始化观察者。
        可以安全地多次调用（后续调用为无操作）。
        """
        if self._initialized:
            return

        if self.hooks:
            try:
                inspect.signature(self.ensemble.step).bind(self.state, None, self.dt, hooks=self.hooks)
            except TypeError as error:
                raise TypeError("Ensemble does not support simulation hooks") from error
        self._call_hooks("validate", self)

        validate_context = getattr(self.ensemble, "validate_context", None)
        if validate_context is not None:
            validate_context(self.context)

        conditions = self._resolve_conditions()

        for init in self.initializer:
            init.initialize(self.state, conditions)

        for op, _ in self.ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(self.state, conditions)

        if hasattr(self.ensemble, "validate_state"):
            self.ensemble.validate_state(self.state)

        operators = getattr(self.ensemble, "op_list", ())
        if operators:
            for op, _ in operators:
                properties = getattr(op, "required_properties", ())
                evaluator = getattr(op, "force_evaluator", None)
                if evaluator is None:
                    evaluator = getattr(self.ensemble, "force_evaluator", None)
                if properties and evaluator is not None:
                    evaluator.validate_properties(properties)
        else:
            evaluator = getattr(self.ensemble, "force_evaluator", None)
            if evaluator is not None:
                evaluator.validate_properties(getattr(self.ensemble, "required_properties", ()))

        for constraint in conditions.constraints:
            constraint.apply(self.state, conditions)

        self.invalidate_caches()
        for updater in self.updaters:
            try:
                updater.initialize(self.state, conditions)
            except BaseException:
                try:
                    self.invalidate_caches()
                except Exception:
                    pass
                raise
            self.invalidate_caches()

        self._call_hooks("on_initialize", self)
        initialize_observers(self.observers, self._output_segments)

        self._initialized = True

    def _clear_execution_plan(self):
        """Publish resident state and release owned execution resources."""
        previous = self._execution_plan
        if previous is not None and getattr(previous, "resident_state", None) is not None:
            native = getattr(previous, "resident_execution", None)
            if native is not None and not self._failed:
                try:
                    previous.validate()
                except RuntimeError:
                    # Changed structure can be cleared/reprepared, never replayed.
                    pass
                else:
                    try:
                        native.publish_boundary()
                    except BaseException as error:
                        self._hook_error(error)
                        raise
            previous.resident_state.close()
        self._execution_plan = None

    def prepare(self, optimize=True, *, backend="auto"):
        """Prepare dispatch without advancing dynamics beyond initialization.

        ``auto`` prepares local dispatch/fusion; ``device`` also requests the
        supported resident backend. The report describes actual coverage.
        ``optimize=False`` clears the plan while retaining the current state.
        Structural edits require another prepare(); numerical arrays stay live.
        """
        self._checkpoint_started = True
        if backend not in ("auto", "device"):
            raise ValueError("backend must be auto or device")
        start = time.perf_counter()
        self._clear_execution_plan()
        if not optimize:
            return {
                "optimized": [],
                "fallbacks": [],
                "backend": "generic",
                "captured": [],
                "operator_compilation": [],
                "execution_type": "fallback",
                "native_fragments": [],
                "python_boundaries": [],
                "readback_boundaries": [],
                "hotpp_native_bridge": False,
                "hotpp_native_bridge_reason": "no resident HotPP graph",
                "hotpp_cell_cache_abi": None,
                "hotpp_cell_cache": False,
                "hotpp_cell_cache_reason": "no resident HotPP graph",
                "hotpp_displacement_abi": None,
                "hotpp_displacement": False,
                "hotpp_displacement_reason": "no resident HotPP graph",
                "buffer_bytes": 0,
                "prepare_seconds": time.perf_counter() - start,
            }

        self.initialize()
        from ._execution import ExecutionPlan

        plan = ExecutionPlan(self, backend=backend)
        self._execution_plan = plan
        has_native_loop = getattr(plan, "resident_execution", None) is not None
        if has_native_loop:
            native = plan.resident_execution
            hotpp = native.hotpp
            native_fragments = ["op_list native integration", "shared neighbors",
                                hotpp.label if hotpp else "NEP candidate CSR"]
            if hotpp is None or native.binding.cv_size:
                native_fragments.append(native.sampling_implementation)
            native_fragments.append("commit")
            python_boundaries = ["public run/step", "observers and output events"]
            readback_boundaries = [
                "neighbor validity/rebuild/allocation",
                "HotPP active edge count and finite outputs" if hotpp else "NEP allocation status",
            ]
            if hotpp and hotpp.bridge:
                readback_boundaries[1] = "HotPP grouped status and active edge count when candidates exceed capacity"
                native_fragments.append("HotPP native_cuda I/O bridge")
                if hotpp.cell_cache:
                    native_fragments.append("HotPP validated cell reuse")
                    if hotpp.displacement:
                        native_fragments.append("HotPP fixed-cell Verlet check")
            if plan.resident_execution.binding.cv_size:
                readback_boundaries.extend(["dynamic sampling pair count", "sampling output and commit validation"])
        else:
            native_fragments = list(plan.captured)
            hybrid = getattr(plan, "hybrid_execution", None)
            python_boundaries = (["step lifecycle", *sorted({b.reason for b in hybrid.boundaries})]
                                 if hybrid is not None else ["per-step Python dispatch"])
            readback_boundaries = ["existing provider checks"]
        return {
            "optimized": list(plan.optimized),
            "fallbacks": list(plan.fallbacks),
            "backend": plan.backend,
            "resident_edge_capacity": native.hotpp.capacity if has_native_loop and native.hotpp else None,
            "hotpp_native_bridge": bool(has_native_loop and native.hotpp and native.hotpp.bridge),
            "hotpp_native_bridge_reason": (native.hotpp.bridge_reason if has_native_loop and native.hotpp
                                           else "no resident HotPP graph"),
            "hotpp_cell_cache_abi": native.hotpp.cell_cache_abi if has_native_loop and native.hotpp else None,
            "hotpp_cell_cache": bool(has_native_loop and native.hotpp and native.hotpp.cell_cache),
            "hotpp_cell_cache_reason": (native.hotpp.cell_cache_reason if has_native_loop and native.hotpp
                                        else "no resident HotPP graph"),
            "hotpp_displacement_abi": native.hotpp.displacement_abi if has_native_loop and native.hotpp else None,
            "hotpp_displacement": bool(has_native_loop and native.hotpp and native.hotpp.displacement),
            "hotpp_displacement_reason": (native.hotpp.displacement_reason if has_native_loop and native.hotpp
                                          else "no resident HotPP graph"),
            "execution_type": getattr(plan, "execution_type", "fallback"),
            "native_fragments": native_fragments,
            "python_boundaries": python_boundaries,
            "readback_boundaries": readback_boundaries,
            "captured": list(plan.captured),
            "operator_compilation": list(getattr(plan, "operator_compilation", ())),
            "buffer_bytes": plan.buffer_bytes,
            "buffer_bytes_scope": (
                "Resident CuPy storage and captured CuPy pools only; excludes Torch "
                "graph pools, candidate buffers, NEP allocations and driver graph "
                "metadata. Use allocation traces for peak memory."
            ),
            "prepare_seconds": time.perf_counter() - start,
        }

    def step(self) -> None:
        """Advance one full timestep, then commit hooks before observation."""
        if self._failed:
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        if self._execution_plan is not None and not self._prepared_run_depth:
            self._execution_plan.validate()
        self._checkpoint_started = self._checkpoint_busy = True
        try:
            native = getattr(self._execution_plan, "resident_execution", None)
            if native is not None:
                native.run(1)
            else:
                self._step()
        except BaseException as error:
            self._checkpoint_ready = False
            self._hook_error(error)
            raise
        finally:
            self._checkpoint_busy = False
        self._checkpoint_ready = True
        if not self._prepared_run_depth:
            self._checkpoint_after_step()

    def _step(self) -> None:
        """Advance the simulation by one timestep.
        将模拟向前推进一个时间步。

        Calls ensemble.step() to propagate dynamics, updates internal time
        and step counter, and notifies all observers.
        / 调用 ensemble.step() 传播动力学，更新内部时间和步数计数器，
        并通知所有观察者。
        """
        conditions = self._begin_step()
        if self._execution_plan is not None:
            self._execution_plan.execute(self.state, conditions, self.dt)
        elif self.hooks:
            self.ensemble.step(self.state, conditions, self.dt, hooks=self.hooks)
        else:
            self.ensemble.step(self.state, conditions, self.dt)
        self._finish_step(conditions)

    def _begin_step(self):
        """Shared ordinary/group lifecycle before integrating one step."""
        if not self._initialized:
            self.initialize()
        conditions = self._resolve_conditions()
        if self._execution_plan is not None:
            from ._execution import custom_conditions
            if custom_conditions(self.context):
                self._execution_plan.validate()
        self._call_hooks("before_step", self)
        return conditions

    def _finish_step(self, conditions):
        """Commit the existing updater/hook/observer lifecycle exactly once."""
        self.time += self.dt
        self.step_count += 1

        for updater in self.updaters:
            try:
                changed = updater.update(self.state, conditions, self.step_count)
            except BaseException:
                try:
                    self.invalidate_caches()
                except Exception:
                    pass  # Preserve the original updater error.
                raise
            self.invalidate_caches(changed)
            if self._execution_plan is not None:
                self._execution_plan.validate()

        self._call_hooks("after_step", self)
        if self._execution_plan is None:
            notify_observers(self.observers, self)
        else:
            for observer in due_observers(self.observers, self.step_count):
                notify_observer(observer, self)
                self._execution_plan.validate()

    def force_evaluators(self):
        """All declared force routes owned by this simulation's components."""
        owners = (*(op for op, _ in getattr(self.ensemble, "op_list", ())),
                  self.ensemble, *self.hooks, *self.updaters)
        return distinct_evaluators(evaluator for owner in owners
                                   for evaluator in component_evaluators(owner))

    def invalidate_caches(self, fields=None):
        """Notify caches after external writes; None denotes unknown changes."""
        fields = normalize_fields(fields)
        if fields == frozenset():
            return
        callback = getattr(self.ensemble, "on_state_modified", None)
        if callable(callback):
            callback(fields)
        for evaluator in self.force_evaluators():
            invalidate = getattr(evaluator, "invalidate", None)
            if callable(invalidate):
                invalidate(fields, state=self.state, context=self.conditions)

    def run(self, nsteps: int) -> None:
        """Run the simulation for a specified number of steps.
        运行模拟指定的步数。

        Args:
            nsteps: Number of timesteps to simulate. / 要模拟的时间步数。
        """
        if self._failed:
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        self._checkpoint_started = True
        if self._checkpoint_interval is None or nsteps <= 0:
            return self._run(nsteps)
        from operator import index
        remaining = index(nsteps)
        while remaining:
            count = min(remaining, self._checkpoint_interval - self.step_count % self._checkpoint_interval)
            self._run(count)
            self._checkpoint_after_step()
            remaining -= count

    def _run(self, nsteps):
        if self._execution_plan is not None:
            self._execution_plan.validate()
        begin_run = getattr(self.ensemble, "begin_run", None)
        end_run = getattr(self.ensemble, "end_run", None)
        if begin_run is not None:
            begin_run()
            if self._execution_plan is not None:
                self._execution_plan.validate()
        self._prepared_run_depth += 1
        try:
            try:
                native = getattr(self._execution_plan, "resident_execution", None)
                if native is not None:
                    if self._failed:
                        raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
                    try:
                        self._checkpoint_busy = True
                        native.run(nsteps)
                        if nsteps > 0:
                            self._checkpoint_ready = True
                    except BaseException as error:
                        self._hook_error(error)
                        raise
                    finally:
                        self._checkpoint_busy = False
                else:
                    for _ in range(nsteps):
                        self.step()
            except BaseException:
                if end_run is not None:
                    try:
                        end_run()
                    except Exception:
                        pass  # Preserve the integration error after flushing checks.
                raise
            else:
                if end_run is not None:
                    end_run()
        except BaseException:
            self._checkpoint_ready = False
            raise
        finally:
            self._prepared_run_depth -= 1

    def finalize(self) -> None:
        """Finalize the simulation.
        最终确定模拟。

        Calls finalize() on all observers to perform cleanup and final output.
        / 调用所有观察者的 finalize()，以执行清理和最终输出。
        """
        try:
            for updater in self.updaters:
                finalize = getattr(updater, "finalize", None)
                if finalize is not None:
                    finalize()
            finalize_observers(self.observers, self._output_segments)
        finally:
            self._call_hooks("on_finalize", self)


_PARALLEL_ORIGINALS = {name: getattr(Simulation, name) for name in
    ('initialize', '_begin_step', '_finish_step', '_step', 'step', 'run')}
