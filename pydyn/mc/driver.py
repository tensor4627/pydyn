"""Standalone Monte Carlo driver with sweep semantics."""

from typing import Any, Iterable, List, Optional

import numpy as np

from .._driver_checkpoint import CheckpointDriver
from .._validation import _validate_positive_real
from ..observers import finalize_observers, initialize_observers, notify_observers


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


class MonteCarlo(CheckpointDriver):
    """Drive a sampler in sweeps that carry no physical-time meaning."""

    def __init__(
        self,
        state: Any,
        context: Any,
        sampler: Any,
        attempts_per_sweep: Optional[int] = None,
        observers: Optional[Iterable[Any]] = None,
    ) -> None:
        self.state = state
        self.context = context
        self.sampler = sampler
        self.attempts_per_sweep = (
            None
            if attempts_per_sweep is None
            else _positive_integer(attempts_per_sweep, "attempts_per_sweep")
        )
        self.observers: List[Any] = list(observers or [])
        self.conditions: Any = None
        self.step_count = 0
        self._initialized = False

    @staticmethod
    def _checkpoint_adapter():
        from . import checkpoint
        return checkpoint

    def _check_entry(self):
        if getattr(self, "_failed", False):
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")
        self._checkpoint_started = True

    @property
    def attempt_count(self) -> int:
        """Return the sampler's completed attempt count."""
        return self.sampler.attempt_count

    @property
    def statistics(self):
        """Expose per-move sampler statistics."""
        return self.sampler.statistics

    @property
    def acceptance_rate(self) -> float:
        """Expose the aggregate sampler acceptance rate."""
        return self.sampler.acceptance_rate

    def _resolve_conditions(self):
        self.conditions = self.context.resolve(step=self.step_count, time=0.0)
        return self.conditions

    def initialize(self) -> None:
        """Initialize sampler and observers once."""
        self._check_entry()
        if self._initialized:
            return
        conditions = self._resolve_conditions()
        _validate_positive_real(conditions.target_temp, "target_temp")
        self.sampler.initialize(self.state, conditions)
        if self.attempts_per_sweep is None:
            self.attempts_per_sweep = _positive_integer(
                self.sampler.default_attempts(self.state),
                "attempts_per_sweep",
            )
        initialize_observers(self.observers)
        self._initialized = True

    def step(self) -> None:
        """Run one sweep, increment the sweep counter, and notify observers."""
        self._check_entry()
        self._checkpoint_busy = True
        try:
            self._sweep()
        except BaseException:
            self._checkpoint_ready = False
            raise
        finally:
            self._checkpoint_busy = False
        self._checkpoint_ready = True
        self._checkpoint_after_step()

    def _sweep(self):
        if not self._initialized:
            self.initialize()
        conditions = self._resolve_conditions()
        assert self.attempts_per_sweep is not None
        self.sampler.run_attempts(
            self.state, conditions, self.attempts_per_sweep
        )
        self.step_count += 1
        notify_observers(self.observers, self)

    def run(self, nsweeps: int) -> None:
        """Run a nonnegative number of Monte Carlo sweeps."""
        self._check_entry()
        count = _nonnegative_integer(nsweeps, "nsweeps")
        for _ in range(count):
            self.step()

    def finalize(self) -> None:
        """Finalize observer resources."""
        finalize_observers(self.observers, self._output_segments)
