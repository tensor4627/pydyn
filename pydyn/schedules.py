"""Backend-independent schedules for time-dependent simulation targets."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Protocol, Tuple


class Schedule(Protocol):
    """A scalar value resolved from the simulation clock."""

    def value_at(self, *, step: int, time: float) -> float:
        """Return the value at an absolute step and physical time."""
        ...


def _finite(value: Real, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class Constant:
    """A scalar target that does not change with time."""

    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite(self.value, "value"))

    def value_at(self, *, step: int, time: float) -> float:
        return self.value


@dataclass(frozen=True)
class LinearRamp:
    """A linear target ramp clamped outside its time interval."""

    start: float
    stop: float
    start_time: float
    end_time: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _finite(self.start, "start"))
        object.__setattr__(self, "stop", _finite(self.stop, "stop"))
        object.__setattr__(
            self, "start_time", _finite(self.start_time, "start_time")
        )
        object.__setattr__(self, "end_time", _finite(self.end_time, "end_time"))
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time")

    def value_at(self, *, step: int, time: float) -> float:
        fraction = min(
            1.0,
            max(
                0.0,
                (float(time) - self.start_time)
                / (self.end_time - self.start_time),
            ),
        )
        return self.start + fraction * (self.stop - self.start)


@dataclass(frozen=True)
class PiecewiseConstant:
    """A right-continuous piecewise-constant schedule."""

    points: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        points = tuple(
            (_finite(time, "time"), _finite(value, "value"))
            for time, value in self.points
        )
        if not points:
            raise ValueError("PiecewiseConstant requires at least one point")
        times = tuple(time for time, _ in points)
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError("PiecewiseConstant times must be strictly increasing")
        object.__setattr__(self, "points", points)

    def value_at(self, *, step: int, time: float) -> float:
        current = self.points[0][1]
        for point_time, value in self.points:
            if time < point_time:
                break
            current = value
        return current


def as_schedule(value) -> Schedule:
    """Normalize a real scalar or structural schedule."""
    if isinstance(value, Real):
        return Constant(value)
    if callable(getattr(value, "value_at", None)):
        return value
    raise TypeError("Expected a real number or Schedule")


__all__ = [
    "Schedule",
    "Constant",
    "LinearRamp",
    "PiecewiseConstant",
    "as_schedule",
]


# Original implementations eligible for native execution.
_RESIDENT_SCHEDULE_VALUES = {Constant: Constant.value_at, LinearRamp: LinearRamp.value_at}
