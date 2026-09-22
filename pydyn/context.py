"""Simulation context, target-stress schedules, and resolved conditions."""

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import List, Mapping, Optional, Sequence

from .constants import Constants
from .protocols import ConstraintLike, StateLike
from .schedules import Constant, Schedule, as_schedule


STRESS_COMPONENTS = ("x", "y", "z", "xy", "xz", "yz")


def _canonical_pressure_unit(unit: str) -> str:
    aliases = {
        "bar": "bar",
        "gpa": "GPa",
        "GPa": "GPa",
        "ev/a^3": "eV/A^3",
        "eV/A^3": "eV/A^3",
        "ev/ang^3": "eV/A^3",
        "eV/Ang^3": "eV/A^3",
        "ev/angstrom^3": "eV/A^3",
        "eV/Angstrom^3": "eV/A^3",
    }
    try:
        return aliases[unit]
    except KeyError as exc:
        raise ValueError(f"Unsupported pressure unit: {unit}") from exc


def pressure_to_eVA3(pressure: Optional[float], unit: str = "bar") -> Optional[float]:
    """Convert pressure to the internal unit eV/Angstrom^3."""
    if pressure is None:
        return None
    unit = _canonical_pressure_unit(unit)
    if unit == "eV/A^3":
        return pressure
    if unit == "bar":
        return pressure * Constants.pV_to_e
    if unit == "GPa":
        return pressure * 10000 * Constants.pV_to_e
    raise AssertionError("unreachable pressure unit")


def pressure_from_eVA3(pressure: Optional[float], unit: str = "bar") -> Optional[float]:
    """Convert pressure from eV/Angstrom^3 to a requested unit."""
    if pressure is None:
        return None
    unit = _canonical_pressure_unit(unit)
    if unit == "eV/A^3":
        return pressure
    if unit == "bar":
        return pressure * Constants.e_to_pV
    if unit == "GPa":
        return pressure * Constants.e_to_pV / 10000
    raise AssertionError("unreachable pressure unit")


@dataclass(frozen=True)
class _ConvertedPressureSchedule:
    source: Schedule
    factor: float

    def value_at(self, *, step: int, time: float) -> float:
        value = float(self.source.value_at(step=step, time=time)) * self.factor
        if not math.isfinite(value):
            raise ValueError("Target stress schedule values must be finite")
        return value


class TargetStress:
    """Named stress-component schedules stored in internal pressure units."""

    def __init__(self, components: Mapping[str, object], unit: str = "bar") -> None:
        factor = pressure_to_eVA3(1.0, unit)
        schedules = {}
        for component, value in components.items():
            if component not in STRESS_COMPONENTS:
                raise ValueError(f"Unsupported stress component: {component}")
            schedules[component] = _ConvertedPressureSchedule(
                as_schedule(value),
                factor,
            )
        self._schedules = MappingProxyType(schedules)

    @classmethod
    def constant(
        cls,
        components: Mapping[str, float],
        unit: str = "bar",
    ) -> "TargetStress":
        """Construct constant targets for named stress components."""
        return cls(
            {component: Constant(value) for component, value in components.items()},
            unit=unit,
        )

    @property
    def is_static(self) -> bool:
        return all(
            isinstance(schedule.source, Constant)
            for schedule in self._schedules.values()
        )

    @property
    def components(self):
        return tuple(self._schedules)

    def same_schedule(self, left: str, right: str) -> bool:
        """Return whether two components share an equivalent schedule."""
        try:
            left_schedule = self._schedules[left].source
            right_schedule = self._schedules[right].source
        except KeyError:
            return False
        return (
            left_schedule is right_schedule
            or left_schedule == right_schedule
        )

    def resolve(self, *, step: int, time: float) -> Mapping[str, float]:
        return MappingProxyType(
            {
                component: schedule.value_at(step=step, time=time)
                for component, schedule in self._schedules.items()
            }
        )


def particle_dof(state: StateLike, constraints: Sequence[ConstraintLike]) -> int:
    """Return particle thermal degrees of freedom after constraints."""
    return 3 * state.N - sum(item.removed_dof for item in constraints)


def _temperature(state: StateLike, constraints: Sequence[ConstraintLike]) -> float:
    dof = particle_dof(state, constraints)
    if dof <= 0:
        return 0.0
    return float(2 * state.kinetic_energy / (dof * Constants.kB))


@dataclass(frozen=True)
class ResolvedSimulationContext:
    """Numeric thermodynamic conditions held fixed during one MD step."""

    target_temp: Optional[float]
    target_stress: Mapping[str, float]
    target_stress_is_static: bool
    constraints: Sequence[ConstraintLike]
    reference_target_temp: Optional[float] = None

    def get_target_stress(self, component: str, unit: str = "bar") -> float:
        """Return one resolved stress component in the requested unit."""
        return pressure_from_eVA3(self.target_stress[component], unit)

    def get_temperature(self, state: StateLike) -> float:
        """Compute instantaneous temperature using active particle DOF."""
        return _temperature(state, self.constraints)

    def particle_dof(self, state: StateLike) -> int:
        """Return particle thermal degrees of freedom after constraints."""
        return particle_dof(state, self.constraints)


class SimulationContext:
    """Time-independent simulation settings and scheduled target stress."""

    def __init__(
        self,
        target_temp: Optional[float] = None,
        target_stress: Optional[TargetStress] = None,
        constraints: Optional[List[ConstraintLike]] = None,
    ) -> None:
        """Initialize simulation specifications."""
        if target_stress is not None and not isinstance(target_stress, TargetStress):
            raise TypeError("target_stress must be a TargetStress or None")
        self.target_temp: Optional[float] = target_temp
        self.target_stress = target_stress
        self.constraints: List[ConstraintLike] = (
            constraints if constraints is not None else []
        )

    def resolve(self, *, step: int, time: float) -> ResolvedSimulationContext:
        """Resolve scheduled targets into numeric values for one MD step."""
        if self.target_stress is None:
            target_stress = MappingProxyType({})
            target_stress_is_static = True
        else:
            target_stress = self.target_stress.resolve(step=step, time=time)
            target_stress_is_static = self.target_stress.is_static
        return ResolvedSimulationContext(
            target_temp=(self.target_temp.value_at(step=step, time=time)
                         if callable(getattr(self.target_temp, "value_at", None)) else self.target_temp),
            target_stress=target_stress,
            target_stress_is_static=target_stress_is_static,
            constraints=tuple(self.constraints),
            reference_target_temp=(self.target_temp.value_at(step=0, time=0.)
                                   if callable(getattr(self.target_temp, "value_at", None)) else self.target_temp),
        )

    def get_temperature(self, state: StateLike) -> float:
        """Compute instantaneous temperature using active particle DOF."""
        return _temperature(state, self.constraints)

    def particle_dof(self, state: StateLike) -> int:
        """Return particle thermal degrees of freedom after constraints."""
        return particle_dof(state, self.constraints)


# Original implementations eligible for native execution.
_RESIDENT_RESOLVERS = (SimulationContext.resolve, TargetStress.resolve)

_RESIDENT_THERMAL_METHODS = {
    cls: (cls.get_temperature, cls.particle_dof)
    for cls in (SimulationContext, ResolvedSimulationContext)
}
