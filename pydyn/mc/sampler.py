"""Metropolis-Hastings sampling, move schedules, and statistics."""

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from .energy import NonFiniteEnergyError
from ..forces.cache import normalize_fields
from .random import AttemptRandomStream


@dataclass
class MoveStatistics:
    """Attempt, acceptance, and rejection counters for one move."""

    attempted: int = 0
    accepted: int = 0
    rejected: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.attempted == 0:
            return 0.0
        return self.accepted / self.attempted


class MoveSchedule:
    """Validated weighted selection among uniquely named moves."""

    def __init__(
        self, moves: Iterable[Any], weights: Optional[Iterable[float]] = None
    ) -> None:
        self.moves: Tuple[Any, ...] = tuple(moves)
        if not self.moves:
            raise ValueError("move schedule requires at least one move")
        names = [move.name for move in self.moves]
        if len(set(names)) != len(names):
            raise ValueError("move names must be unique")

        raw_weights: Sequence[Any]
        if weights is None:
            raw_weights = [1.0] * len(self.moves)
        else:
            raw_weights = list(weights)
        if len(raw_weights) != len(self.moves):
            raise ValueError("weights must have one entry per move")
        normalized = []
        for weight in raw_weights:
            if isinstance(weight, (bool, np.bool_)) or not isinstance(
                weight, Real
            ):
                raise TypeError("move weights must be finite positive numbers")
            value = float(weight)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("move weights must be finite and positive")
            normalized.append(value)
        total = sum(normalized)
        self.weights: Tuple[float, ...] = tuple(
            value / total for value in normalized
        )

    def choose(self, rng: np.random.Generator) -> Any:
        """Choose one move using the supplied attempt-local generator."""
        index = int(rng.choice(len(self.moves), p=self.weights))
        return self.moves[index]

    def default_attempts(self, state: Any) -> int:
        """Return the largest natural sweep size among scheduled moves."""
        return max(int(move.default_attempts(state)) for move in self.moves)

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable schedule configuration."""
        return {
            "moves": [move.state_dict() for move in self.moves],
            "weights": list(self.weights),
        }


class MetropolisSampler:
    """Single-trial Metropolis-Hastings sampler with transaction safety."""

    _VERSION = 1

    def __init__(
        self,
        moves: Iterable[Any],
        energy: Any,
        target: Any,
        weights: Optional[Iterable[float]] = None,
        seed: int = 0,
        random_stream: Optional[Any] = None,
    ) -> None:
        self.schedule = MoveSchedule(moves, weights)
        self.energy = energy
        self.target = target
        self.random_stream = (
            AttemptRandomStream(seed) if random_stream is None else random_stream
        )
        self.last_changed_fields = frozenset()
        self.attempt_count = 0
        self.statistics: Dict[str, MoveStatistics] = {
            move.name: MoveStatistics() for move in self.schedule.moves
        }
        self.current_energy: Optional[float] = None
        self._state: Optional[Any] = None
        self._initialized = False

    @property
    def acceptance_rate(self) -> float:
        """Return the aggregate fraction of accepted attempts."""
        accepted = sum(item.accepted for item in self.statistics.values())
        if self.attempt_count == 0:
            return 0.0
        return accepted / self.attempt_count

    @staticmethod
    def _real_scalar(value: Any, name: str) -> float:
        shape = getattr(value, "shape", None)
        if shape is not None:
            if tuple(shape) != ():
                raise TypeError(f"{name} must be a real scalar")
            value = value.item()
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real scalar")
        return float(value)

    def initialize(self, state: Any, conditions: Any) -> None:
        """Validate collaborators and evaluate the current state energy."""
        for move in self.schedule.moves:
            move.validate(state, conditions)
        self.energy.validate(state, conditions)
        self.target.validate(conditions)
        current = self._real_scalar(
            self.energy.total_energy(state, conditions), "current_energy"
        )
        if not math.isfinite(current):
            raise ValueError("current_energy must be finite")
        self.current_energy = current
        self._state = state
        self._initialized = True

    def _require_state(self, state: Any) -> None:
        if not self._initialized:
            raise RuntimeError("sampler must be initialized before use")
        if state is not self._state:
            raise ValueError("sampler is bound to a different state")
        if self.current_energy is None or not math.isfinite(self.current_energy):
            raise RuntimeError("sampler current_energy is not finite")

    @staticmethod
    def _rollback(proposal: Any) -> bool:
        """Revert pending/applied work and report whether state was written."""
        status = getattr(proposal, "status", None)
        wrote_state = status == "applied"
        if status in {"pending", "applied"}:
            proposal.revert()
        return wrote_state

    def _record(self, move_name: str, accepted: bool) -> None:
        item = self.statistics[move_name]
        item.attempted += 1
        if accepted:
            item.accepted += 1
        else:
            item.rejected += 1
        self.attempt_count += 1

    def attempt(self, state: Any, conditions: Any) -> bool:
        """Perform one complete proposal/acceptance transaction."""
        self._require_state(state)
        self.last_changed_fields = frozenset()
        assert self.current_energy is not None
        rng = self.random_stream.generator(self.attempt_count)
        move = self.schedule.choose(rng)
        proposal = None
        used_local_delta = False
        try:
            proposal = move.propose(state, conditions, rng)
            if proposal.state is not state:
                raise ValueError("proposal is bound to a different state")
            try:
                local_delta = self.energy.delta_energy(
                    state, proposal, conditions
                )
            except NonFiniteEnergyError:
                self._rollback(proposal)
                self._record(move.name, False)
                return False
            if local_delta is None:
                proposal.apply()
                self.energy.invalidate()
                try:
                    trial_energy = self._real_scalar(
                        self.energy.total_energy(state, conditions),
                        "trial_energy",
                    )
                except NonFiniteEnergyError:
                    proposal.revert()
                    self.energy.invalidate()
                    self._record(move.name, False)
                    return False
                delta_energy = trial_energy - self.current_energy
            else:
                used_local_delta = True
                delta_energy = self._real_scalar(
                    local_delta, "delta_energy"
                )
                trial_energy = self.current_energy + delta_energy

            if not math.isfinite(delta_energy) or not math.isfinite(trial_energy):
                wrote_state = self._rollback(proposal)
                if wrote_state:
                    self.energy.invalidate()
                self._record(move.name, False)
                return False

            log_target = self._real_scalar(
                self.target.log_weight_ratio(
                    delta_energy, state, proposal, conditions
                ),
                "log_target_ratio",
            )
            log_alpha = log_target + proposal.log_proposal_ratio
            if math.isnan(log_alpha):
                accepted = False
            elif log_alpha >= 0:
                accepted = True
            elif log_alpha == -math.inf:
                accepted = False
            else:
                uniform = float(rng.uniform())
                log_uniform = -math.inf if uniform == 0 else math.log(uniform)
                accepted = log_uniform < log_alpha

            if accepted:
                if proposal.status == "pending":
                    proposal.apply()
                proposal.commit()
                self.last_changed_fields = normalize_fields(
                    getattr(proposal, "metadata", {}).get("changed_fields")
                )
                self.current_energy = float(trial_energy)
                if used_local_delta:
                    self.energy.invalidate()
            else:
                wrote_state = self._rollback(proposal)
                if wrote_state:
                    self.energy.invalidate()
            self._record(move.name, accepted)
            return accepted
        except Exception:
            if proposal is not None:
                self._rollback(proposal)
                self.energy.invalidate()
            raise

    def run_attempts(
        self, state: Any, conditions: Any, attempts: int
    ) -> Sequence[bool]:
        """Run a fixed number of attempts and return their decisions."""
        if isinstance(attempts, (bool, np.bool_)) or not isinstance(
            attempts, (int, np.integer)
        ):
            raise TypeError("attempts must be a nonnegative integer")
        if int(attempts) < 0:
            raise ValueError("attempts must be a nonnegative integer")
        decisions = []
        changed = frozenset()
        for _ in range(int(attempts)):
            decisions.append(self.attempt(state, conditions))
            if changed is None or self.last_changed_fields is None:
                changed = None
            else:
                changed = changed | self.last_changed_fields
        self.last_changed_fields = changed
        return decisions

    def default_attempts(self, state: Any) -> int:
        """Return the schedule-defined natural number of attempts per sweep."""
        return self.schedule.default_attempts(state)

    def synchronize(self, state: Any, conditions: Any) -> None:
        """Recompute current energy after an external state change."""
        self._require_state(state)
        synchronize = getattr(self.energy, "synchronize_energy", None)
        if callable(synchronize):
            value = synchronize(state, conditions)
        else:
            self.energy.invalidate()
            value = self.energy.total_energy(state, conditions)
        current = self._real_scalar(value, "current_energy")
        if not math.isfinite(current):
            raise ValueError("current_energy must be finite")
        self.current_energy = current

    def state_dict(
        self, state: Any = None, conditions: Any = None
    ) -> Dict[str, Any]:
        """Return versioned sampler state for deterministic continuation.

        When ``state`` and ``conditions`` are given, the cached energy is
        first resynchronized against the supplied (bound) state. Embedded
        callers must pass them, because external dynamics may have changed
        the state since the last sampler synchronization.
        """
        if not self._initialized or self.current_energy is None:
            raise RuntimeError("sampler must be initialized before saving state")
        if (state is None) != (conditions is None):
            raise ValueError(
                "state and conditions must be provided together"
            )
        if state is not None:
            self.synchronize(state, conditions)
        return {
            "version": self._VERSION,
            "random_stream": self.random_stream.state_dict(),
            "attempt_count": self.attempt_count,
            "statistics": {
                name: asdict(item) for name, item in self.statistics.items()
            },
            "schedule": self.schedule.state_dict(),
            "current_energy": self.current_energy,
        }

    @staticmethod
    def _nonnegative_integer(value: Any, name: str) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError(f"{name} must be a nonnegative integer")
        result = int(value)
        if result < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        return result

    def _verify_current_energy(self, state, conditions, saved_energy, *, mismatch):
        self.energy.invalidate()
        actual_energy = self._real_scalar(
            self.energy.total_energy(state, conditions), "current_energy"
        )
        if not math.isfinite(actual_energy):
            raise ValueError("current_energy must be finite")
        if not math.isclose(
            actual_energy, saved_energy, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(mismatch)

    def load_state_dict(
        self, saved: Mapping[str, Any], state: Any, conditions: Any
    ) -> None:
        """Restore counters, RNG, and energy after validating configuration."""
        if not isinstance(saved, Mapping):
            raise TypeError("sampler state must be a mapping")
        expected_keys = {
            "version",
            "random_stream",
            "attempt_count",
            "statistics",
            "schedule",
            "current_energy",
        }
        if set(saved) != expected_keys:
            raise ValueError("sampler state has incompatible fields")
        if isinstance(saved["version"], bool) or saved["version"] != self._VERSION:
            raise ValueError("sampler state has unsupported version")
        if saved["schedule"] != self.schedule.state_dict():
            raise ValueError("sampler state schedule does not match configuration")

        attempt_count = self._nonnegative_integer(
            saved["attempt_count"], "attempt_count"
        )
        raw_statistics = saved["statistics"]
        if not isinstance(raw_statistics, Mapping) or set(raw_statistics) != set(
            self.statistics
        ):
            raise ValueError("sampler state statistics do not match move names")
        statistics: Dict[str, MoveStatistics] = {}
        for name, raw in raw_statistics.items():
            if not isinstance(raw, Mapping) or set(raw) != {
                "attempted",
                "accepted",
                "rejected",
            }:
                raise ValueError(f"invalid statistics for move {name!r}")
            attempted = self._nonnegative_integer(
                raw["attempted"], f"statistics[{name}].attempted"
            )
            accepted = self._nonnegative_integer(
                raw["accepted"], f"statistics[{name}].accepted"
            )
            rejected = self._nonnegative_integer(
                raw["rejected"], f"statistics[{name}].rejected"
            )
            if accepted + rejected != attempted:
                raise ValueError(f"inconsistent statistics for move {name!r}")
            statistics[name] = MoveStatistics(attempted, accepted, rejected)
        if sum(item.attempted for item in statistics.values()) != attempt_count:
            raise ValueError("statistics do not sum to attempt_count")

        saved_energy = self._real_scalar(
            saved["current_energy"], "current_energy"
        )
        if not math.isfinite(saved_energy):
            raise ValueError("current_energy must be finite")
        for move in self.schedule.moves:
            move.validate(state, conditions)
        self.energy.validate(state, conditions)
        self.target.validate(conditions)
        self._verify_current_energy(
            state, conditions, saved_energy,
            mismatch="current_energy does not match the restored state energy",
        )

        previous_stream = self.random_stream.state_dict()
        try:
            self.random_stream.load_state_dict(saved["random_stream"])
        except Exception:
            self.random_stream.load_state_dict(previous_stream)
            raise
        self.attempt_count = attempt_count
        self.statistics = statistics
        # Keep the accumulated scalar after independently verifying its value.
        self.current_energy = saved_energy
        self._state = state
        self._initialized = True
