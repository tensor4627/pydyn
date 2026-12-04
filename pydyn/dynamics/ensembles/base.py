"""Base classes for molecular dynamics integration schemes.
分子动力学积分方案的基础类。
"""
from typing import Optional, Any
from contextlib import ExitStack

from ...forces.planning import compile_force_plan, plan_signature
from ...constants import Constants
from ...forces.properties import FORCES


class Ensemble:
    """Base ensemble integrator combining multiple operators.
    组合多个操作符的基础系综积分器。

    Uses operator splitting to compose elementary operators (position
    updates, force/momentum updates, thermostat/barostat operations)
    into a complete integration scheme.
    / 使用算子分裂将基本算子（位置更新、力/动量更新、
    恒温器/恒压器操作）组成完整的积分方案。
    """
    @staticmethod
    def _ordered_union(op_list, attribute):
        """Return a tuple of unique metadata entries in operator order."""
        entries = []
        seen = set()
        for op, _ in op_list:
            for entry in getattr(op, attribute, ()):
                if entry not in seen:
                    entries.append(entry)
                    seen.add(entry)
        return tuple(entries)

    @property
    def required_properties(self):
        """Force properties required by this ensemble's operators."""
        return self._ordered_union(self.op_list, "required_properties")

    @property
    def required_extensions(self):
        """State extensions required by this ensemble's operators."""
        return self._ordered_union(self.op_list, "required_extensions")

    @property
    def modifies(self):
        """State fields modified by this ensemble's operators."""
        return self._ordered_union(self.op_list, "modifies")

    def validate_state(self, state):
        """Validate that the state provides all required extensions."""
        missing = [
            name for name in self.required_extensions
            if not state.has_extension(name)
        ]
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(f"Missing required state extensions: {missing_text}")

    def step(self, state, context, dt, *, hooks=()):
        """Execute one integration step using operator splitting.
        使用算子分裂执行一个积分步。

        Args:
            state: Simulation state to update. / 要更新的模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep in picoseconds. / 时间步（皮秒）。
        """
        signature = plan_signature(self.op_list)
        if getattr(self, "_force_plan_signature", None) != signature:
            self._force_plan = compile_force_plan(self.op_list)
            self._force_plan_signature = signature
        for (op, ts), planned in zip(self.op_list, self._force_plan):
            _apply_operator(op, planned, state, context, dt * ts, hooks)
        for constraint in context.constraints:
            constraint.apply(state, context)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Compute conserved energy quantity for this ensemble (optional).
        计算此系综的守恒能量量（可选）。

        For ensemble-specific integrators like Nosé-Hoover that maintain
        a specific ensemble and conserve a modified Hamiltonian, this method
        should be implemented to return the conserved quantity.
        / 对于维持特定系综并守恒修改的哈密顿量的特定系综积分器
        （如 Nosé-Hoover），应实现此方法以返回守恒量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            Conserved energy value, or None if not applicable.
            / 守恒能量值，或如果不适用则返回 None。
        """
        return None

    def get_pressure(self, state: Any, context: Any) -> Optional[float]:
        """Compute pressure for this ensemble (optional).
        计算此系综的压力（可选）。

        For ensemble-specific integrators that compute pressure (e.g., NPT),
        this method should be implemented to return the pressure.
        / 对于计算压力的特定系综积分器（例如 NPT），
        应实现此方法以返回压力。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            Pressure value in appropriate units, or None if not applicable.
            / 压力值（以适当的单位），或如果不适用则返回 None。
        """
        return None


_ENSEMBLE_STEP = Ensemble.step


def _apply_operator(op, planned, state, context, dt, hooks):
    """Preserve force scopes and geometry notifications in ordinary/group MD."""
    with ExitStack() as scopes:
        for evaluator, requests in planned.requests.items():
            scopes.enter_context(evaluator.planned_requests(state, requests))
        op.apply(state, context, dt)
    if hooks:
        changed = getattr(op, "modifies", None)
        geometry = {"r", "box"} if changed is None else {"r", "box"}.intersection(changed)
        if geometry:
            for hook in hooks:
                callback = getattr(hook, "geometry_changed", None)
                if callback is not None:
                    callback(state, context, frozenset(geometry))


class Operator:
    """Base class for elementary operations in integration schemes.
    积分方案中基本操作的基础类。

    Operators are the building blocks of integration schemes, each performing
    a single type of update (position, momentum, thermostat, barostat, etc.).
    / 算子是积分方案的构建块，每个都执行单一类型的更新
    （位置、动量、恒温器、恒压器等）。
    """
    planning_mode = "opaque"
    required_properties = ()
    required_extensions = ()
    modifies = ()

    def apply(self, state, context, dt):
        """Apply operation to system state for timestep dt.
        在时间步dt内对系统状态应用操作。

        Args:
            state: Simulation state to modify. / 要修改的模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。

        Raises:
            NotImplementedError: If not overridden by subclass.
                / 如果未被子类重写，则引发 NotImplementedError。
        """
        raise NotImplementedError


class PositionOp(Operator):
    """Position update operator: r' = r + dt * v.
    位置更新算子：r' = r + dt * v。

    Updates atomic positions based on current momenta using
    velocity Verlet integration.
    / 使用速度 Verlet 积分根据当前动量更新原子位置。
    """
    planning_mode = "read_then_write"
    modifies = ("r",)

    def apply(self, state, context, dt):
        """Update positions by dt.
        按 dt 更新位置。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。
        """
        from . import _cupy_kernels as kernels

        if kernels.is_cupy_fp64(state.r, state.p, state.m):
            kernels.position_update_fp64(state.p, state.m[:, None], dt, state.r)
        else:
            state.r += dt * state.p / state.m[:, None]


class MomentumOp(Operator):
    """Momentum update operator from forces: p' = p + dt * F.
    来自力的动量更新算子：p' = p + dt * F。

    Computes forces and updates atomic momenta using a ForceEvaluator.
    / 使用 ForceEvaluator 计算力并更新原子动量。
    """
    planning_mode = "read_then_write"
    required_properties = (FORCES,)
    modifies = ("p",)

    def __init__(self, force_evaluator):
        """Initialize with a force evaluator.
        使用力评估器初始化。

        Args:
            force_evaluator: ForceEvaluator instance.
                / ForceEvaluator 实例。
        """
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        """Compute forces and update momenta by dt.
        计算力并按 dt 更新动量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。
        """
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        self._apply_forces(state, context, dt, results[FORCES])

    def _apply_forces(self, state, context, dt, forces):
        """Consume an already evaluated packet; fallback must not evaluate twice."""
        from . import _cupy_kernels as kernels

        if kernels.is_cupy_fp64(state.p, forces):
            kernels.momentum_update_fp64(forces, dt * Constants.e_to_mv2, state.p)
        else:
            state.p += dt * forces * Constants.e_to_mv2

# Stable identities for optional preparation-time lowering; overrides stay opaque.
_POINTWISE_ORIGINALS = (PositionOp.apply, MomentumOp.apply, MomentumOp._apply_forces)
