"""Monte Carlo updates embedded at Simulation step boundaries."""

from typing import Any, Optional

import numpy as np


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


class MonteCarloUpdater:
    """Run sampler attempts after every ``interval`` completed MD steps."""

    _STATE_VERSION = 1

    def __init__(self, sampler: Any, interval: int, attempts: int) -> None:
        self.sampler = sampler
        self.interval = _positive_integer(interval, "interval")
        self.attempts = _positive_integer(attempts, "attempts")
        self._state: Optional[Any] = None
        self._initialized = False

    def force_evaluators(self):
        """Declare the sampler's energy route without exposing it to drivers."""
        evaluator = getattr(getattr(self.sampler, 'energy', None), 'force_evaluator', None)
        return () if evaluator is None else (evaluator,)

    def initialize(self, state: Any, conditions: Any) -> None:
        """Validate and bind the shared sampler to the Simulation state."""
        if self._initialized:
            if state is not self._state:
                raise ValueError("MonteCarloUpdater is bound to a different state")
            return
        self.sampler.initialize(state, conditions)
        self._state = state
        self._initialized = True

    def update(
        self, state: Any, conditions: Any, completed_step: int
    ):
        """Synchronize and sample when the completed-step cadence is due."""
        step = _positive_integer(completed_step, "completed_step")
        if not self._initialized:
            raise RuntimeError("MonteCarloUpdater must be initialized before update")
        if state is not self._state:
            raise ValueError("MonteCarloUpdater is bound to a different state")
        if step % self.interval != 0:
            return frozenset()
        self.sampler.synchronize(state, conditions)
        self.sampler.run_attempts(state, conditions, self.attempts)
        return getattr(self.sampler, "last_changed_fields", None)

    def finalize(self) -> None:
        """Finalize the updater lifecycle; the sampler owns no resources."""

    def checkpoint_config(self):
        """Describe restart settings, including route-independent sampler controls."""
        from .checkpoint import sampler_configuration

        return {
            "interval": self.interval,
            "attempts": self.attempts,
            "sampler": sampler_configuration(self.sampler, include_evaluator=False),
        }

    def state_dict(self, state: Any, conditions: Any) -> dict:
        """Snapshot cadence configuration and sampler state for restart.

        MD steps between MC updates leave the sampler's energy cache stale,
        so the sampler snapshot is taken after refreshing its energy from the
        current state. The cadence (``interval``, ``attempts``) is stored
        alongside and verified on restore, because loading into an updater
        with a different cadence would silently change the trajectory.
        """
        if not self._initialized:
            raise RuntimeError("MonteCarloUpdater must be initialized before saving state")
        if state is not self._state:
            raise ValueError("MonteCarloUpdater is bound to a different state")
        return {
            "version": self._STATE_VERSION,
            "interval": self.interval,
            "attempts": self.attempts,
            "sampler": self.sampler.state_dict(state, conditions),
        }

    def load_state_dict(self, saved: Any, state: Any, conditions: Any) -> None:
        """Restore a snapshot after verifying cadence configuration."""
        if not isinstance(saved, dict) or set(saved) != {
            "version",
            "interval",
            "attempts",
            "sampler",
        }:
            raise ValueError("updater state has incompatible fields")
        if isinstance(saved["version"], bool) or saved["version"] != self._STATE_VERSION:
            raise ValueError("updater state has unsupported version")
        if saved["interval"] != self.interval or saved["attempts"] != self.attempts:
            raise ValueError(
                "updater state cadence does not match configuration "
                f"(saved interval={saved['interval']}, attempts={saved['attempts']})"
            )
        self.sampler.load_state_dict(saved["sampler"], state, conditions)
        self._state = state
        self._initialized = True
