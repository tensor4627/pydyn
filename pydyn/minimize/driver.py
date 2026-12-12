"""Minimization driver coordinating optimizer, force model, and observers.
协调优化器、力场模型和观察者的能量最小化驱动程序。
"""

from typing import List, Optional, Any
import cupy as cp

from .._driver_checkpoint import CheckpointDriver
from ..observers import finalize_observers, initialize_observers, notify_observers
from ..protocols import DOFAdapterLike, ForceEvaluatorLike, ObserverCallable, OptimizerLike


class DOFForceEvaluator:
    """Evaluate generalized forces for a minimization DOF adapter.
    为最小化自由度适配器评估广义力。
    """

    def __init__(
        self,
        adapter: DOFAdapterLike,
        force_evaluator: ForceEvaluatorLike,
        context: Any,
    ) -> None:
        self.adapter = adapter
        self.force_evaluator = force_evaluator
        self.context = context

    def evaluate(self):
        """Compute and return generalized forces for the current state."""
        results = self.force_evaluator.compute(
            self.adapter.state, self.context, properties=self.adapter.required_properties
        )
        return self.adapter.project_forces(results)


class Minimization(CheckpointDriver):
    """Driver for structural optimization.
    结构优化驱动程序。

    Analogous to Simulation for dynamics: it owns the run loop, step counter,
    and observer notification. The optimizer (e.g. FIRE) owns only the
    algorithm state; the adapter owns the DOF mapping.
    / 类似于动力学的 Simulation：它拥有运行循环、步数计数器和观察者通知。
    优化器（如 FIRE）只拥有算法状态；适配器拥有自由度映射。

    Example:
        dof = CompositeDOF(state, [AtomDOF(state), SpinDOF(state)])
        opt = FIRE()
        min_driver = Minimization(dof, opt, force_evaluator, context)
        n_steps = min_driver.run(max_steps=1000, fmax=0.05)

    Attributes:
        adapter: DOF adapter mapping state to flat arrays.
            / 将状态映射到平坦数组的自由度适配器。
        optimizer: Optimizer instance (e.g. FIRE). / 优化器实例（如 FIRE）。
        force_evaluator: ForceEvaluator. / 力评估器。
        context: Simulation context. / 模拟环境。
        observers: List of observer callables receiving this Minimization.
            / 接收此 Minimization 的观察者可调用列表。
        step_count: Number of steps taken so far. / 迄今为止执行的步数。
    """

    def __init__(
        self,
        adapter: DOFAdapterLike,
        optimizer: OptimizerLike,
        force_evaluator: ForceEvaluatorLike,
        context: Any,
        observers: Optional[List[ObserverCallable]] = None,
    ) -> None:
        """
        Args:
            adapter: DOF adapter exposing get_x/set_x/project_forces.
                / 暴露 get_x/set_x/project_forces 的自由度适配器。
            optimizer: Optimizer with update(x, forces) method (e.g. FIRE).
                / 具有 update(x, forces) 方法的优化器（如 FIRE）。
            force_evaluator: ForceEvaluator instance. / 力评估器实例。
            context: Simulation context. / 模拟环境。
            observers: Optional list of observer objects (compatible with
                pydyn.observers.Observer) invoked after each step.
                / 每步之后调用的观察者对象列表（兼容 pydyn.observers.Observer）。
        """
        self.adapter = adapter
        self.optimizer = optimizer
        self.force_evaluator = force_evaluator
        self.force_evaluator.validate_properties(self.adapter.required_properties)
        self.context = context
        self.observers: List[ObserverCallable] = observers or []
        self.step_count: int = 0
        self.evaluator = DOFForceEvaluator(adapter, force_evaluator, context)
        self.current_forces = None
        self.converged: bool = False

    @staticmethod
    def _checkpoint_adapter():
        from . import checkpoint
        return checkpoint

    def _resume_output(self):
        super()._resume_output()
        # The restore initialized these observers before loading their history.
        # Direct steps can use them immediately; the next run takes over their lifecycle.
        self._resumed_observers = tuple(self.observers)

    @property
    def state(self):
        """Current simulation state, forwarded from the adapter.
        当前模拟状态，从适配器转发。

        Exposes state so that observers designed for Simulation
        (e.g. TrajectoryWriter, TableLogger) work without modification.
        / 暴露状态，使为 Simulation 设计的观察者（如 TrajectoryWriter、TableLogger）
        无需修改即可使用。
        """
        return self.adapter.state

    def step(self, forces=None) -> None:
        """Advance the optimization by one step and notify observers.
        将优化推进一步并通知观察者。
        """
        if getattr(self, "_failed", False):
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        self._checkpoint_started = True
        self._checkpoint_ready = False
        self._checkpoint_busy = True
        try:
            self._step(forces)
        finally:
            self._checkpoint_busy = False
        self._checkpoint_ready = True
        if not getattr(self, "_inside_run", False):
            self._checkpoint_after_step()

    def _step(self, forces):
        if forces is None:
            forces = self.evaluator.evaluate()

        x = self.adapter.get_x()
        x_next = self.optimizer.update(x, forces)
        self.adapter.set_x(x_next)

        self.step_count += 1
        self.current_forces = self.evaluator.evaluate()

        notify_observers(self.observers, self)

    def run(self, max_steps: int, fmax: float = 0.05) -> int:
        """Run until convergence or max_steps is reached.
        运行直到收敛或达到 max_steps。

        Calls initialize() on observers before the loop and finalize()
        after, matching the Simulation interface so that observers like
        TrajectoryWriter and TableLogger work without modification.
        / 在循环前调用观察者的 initialize()，循环后调用 finalize()，
        与 Simulation 接口匹配，使 TrajectoryWriter、TableLogger 等观察者无需修改即可使用。

        Each step uses the forces already known for the current state, then
        evaluates the forces at the updated state for convergence and logging.
        / 每步使用当前状态已知的力，然后评估更新后状态的力用于收敛判断和日志。

        Args:
            max_steps: Maximum number of optimizer steps.
                / 最大优化步数。
            fmax: Convergence threshold: max |force component| < fmax.
                / 收敛阈值：max |力分量| < fmax。

        Returns:
            Total number of steps taken (including steps before this call).
            / 执行的步骤总数（包括此调用之前的步骤）。
        """
        if getattr(self, "_failed", False):
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        self._checkpoint_started = True
        resumed = {id(obs) for obs in getattr(self, "_resumed_observers", ())}
        initialize_observers((obs for obs in self.observers if id(obs) not in resumed),
                             self._output_segments)
        self._resumed_observers = ()
        try:
            self.converged = False
            self.current_forces = self.evaluator.evaluate()
            if self._forces_converged(fmax):
                self.converged = True
                self._checkpoint_ready = True
                return self.step_count

            self._inside_run = True
            for _ in range(max_steps):
                self.step(self.current_forces)
                self.converged = self._forces_converged(fmax)
                self._checkpoint_after_step()
                if self.converged:
                    break
        finally:
            self._inside_run = False
            finalize_observers(self.observers, self._output_segments)
        return self.step_count

    def _forces_converged(self, fmax: float) -> bool:
        """Check convergence from current generalized forces."""
        if self.current_forces is None:
            return False
        return bool(cp.max(cp.abs(self.current_forces)) < fmax)
