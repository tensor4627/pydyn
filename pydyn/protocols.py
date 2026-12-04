"""Structural protocols for PyDyn extension points.
PyDyn 扩展点的结构化协议。

The protocols in this module intentionally avoid importing concrete PyDyn
classes or GPU backends. They describe the small interfaces used by drivers,
contexts, force routing, and minimization without changing runtime behavior.
/ 本模块中的协议有意避免导入具体 PyDyn 类或 GPU 后端。它们描述驱动器、
上下文、力场路由和最小化模块使用的小型接口，而不改变运行时行为。
"""

from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence


class StateLike(Protocol):
    """Minimal state interface used by drivers and context helpers."""

    N: int
    kinetic_energy: float


class ConstraintLike(Protocol):
    """Constraint interface used by SimulationContext and drivers."""

    removed_dof: int

    def apply(self, state: Any, context: Any) -> None:
        """Apply the constraint to a state/context pair."""
        ...


class InitializerLike(Protocol):
    """Initializer interface used by Simulation.initialize()."""

    def initialize(self, state: Any, context: Any) -> None:
        """Initialize a state using resolved numeric conditions."""
        ...


class ObserverCallable(Protocol):
    """Required observer interface: a callable receiving the active driver."""

    def __call__(self, driver: Any) -> None:
        """Observe a simulation or minimization driver."""
        ...


class InitializableObserver(Protocol):
    """Optional observer lifecycle hook for resource initialization."""

    def initialize(self) -> None:
        """Initialize observer resources."""
        ...


class FinalizableObserver(Protocol):
    """Optional observer lifecycle hook for resource cleanup."""

    def finalize(self) -> None:
        """Finalize observer resources."""
        ...


class ForceProviderLike(Protocol):
    """Force provider interface used by ForceRegistry and ForceEvaluator.

    ``implemented_properties`` is intentionally not required here. Some
    providers declare capabilities up front, while others are validated by the
    results they return from ``compute``.
    """

    results: Dict[str, Any]

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> None:
        """Compute requested properties into ``results``."""
        ...


class DeclaredForceProviderLike(ForceProviderLike, Protocol):
    """Optional force provider capability declaration protocol."""

    implemented_properties: List[str]


class ForceEvaluatorLike(Protocol):
    """Force evaluator interface used by drivers and operators."""

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that all requested properties can be produced."""
        ...

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute and return requested force properties."""
        ...


class EnsembleLike(Protocol):
    """Ensemble interface used by Simulation."""

    op_list: Sequence[Any]

    def step(self, state: Any, context: Any, dt: float) -> None:
        """Advance state using conditions resolved for this integration step."""
        ...


class UpdaterLike(Protocol):
    """State updater executed at completed Simulation step boundaries."""

    def initialize(self, state: Any, context: Any) -> None:
        """Validate and initialize the updater against resolved conditions."""
        ...

    def update(self, state: Any, context: Any, completed_step: int) -> Optional[Iterable[str]]:
        """Return changed fields, empty for no change, or None for unknown changes."""
        ...

    def finalize(self) -> None:
        """Optionally finalize updater resources."""
        ...


class DOFAdapterLike(Protocol):
    """Minimization degree-of-freedom adapter interface."""

    state: Any
    required_properties: List[str]

    def get_x(self) -> Any:
        """Return current DOF values."""
        ...

    def set_x(self, x: Any) -> None:
        """Write DOF values back to state."""
        ...

    def project_forces(self, results: Dict[str, Any]) -> Any:
        """Project force-evaluator results into optimizer force space."""
        ...

    def n_dof(self) -> int:
        """Return number of exposed degrees of freedom."""
        ...


class OptimizerLike(Protocol):
    """Optimizer interface used by Minimization."""

    def update(self, x: Any, forces: Any) -> Any:
        """Return updated DOF values from current values and forces."""
        ...


class ForceEvaluatorOwner(Protocol):
    """Optional explicit ownership shared by operators, hooks and updaters."""

    def force_evaluators(self) -> Iterable[ForceEvaluatorLike]:
        """Pure ownership query; an empty iterable means no owned evaluator."""
        ...


class StatefulComponent(Protocol):
    """Optional owned restart payload shared by updaters/operators/extensions."""

    def state_dict(self, state: Any, conditions: Any) -> Dict[str, Any]:
        ...

    def load_state_dict(self, payload: Dict[str, Any], state: Any, conditions: Any) -> None:
        ...
