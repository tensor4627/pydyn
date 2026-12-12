"""GPU Uhlenbeck--Ford reference potential.

The implementation matches LAMMPS ``pair_style ufm`` and its optional
``pair_modify shift yes`` energy offset. Pair parameters are explicit for each unordered atomic-
number pair; no mixing rule is applied implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import cupy as cp

from ..constants import Constants
from .._validation import _validate_positive_real
from ..neighbors import NeighborRequest
from ._validation import validate_external_half_images, validate_neighbor_packet
from .base import ForceModel
from .checkpoint import neighbor_identity
from .cache import GEOMETRY_FIELDS, InputSnapshot, neighbor_parameter_key
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


@dataclass(frozen=True)
class UFMParameter:
    """One UFM pair parameter set in eV and Angstrom."""

    epsilon: float
    sigma: float
    cutoff: float
    shifted: bool = False

    def __post_init__(self):
        object.__setattr__(self, "epsilon", _validate_positive_real(self.epsilon, "epsilon"))
        object.__setattr__(self, "sigma", _validate_positive_real(self.sigma, "sigma"))
        object.__setattr__(self, "cutoff", _validate_positive_real(self.cutoff, "cutoff"))
        if not isinstance(self.shifted, bool):
            raise TypeError("shifted must be a bool")

    @classmethod
    def scaled(cls, *, p, temperature, sigma, cutoff=None, shifted=False):
        """Construct the scaled-UF convention ``epsilon = p k_B T``."""
        p = _validate_positive_real(p, "p")
        temperature = _validate_positive_real(temperature, "temperature")
        sigma = _validate_positive_real(sigma, "sigma")
        if cutoff is None:
            cutoff = 4.0 * sigma
        return cls(p * Constants.kB * temperature, sigma, cutoff, shifted)


def _pair_key(pair):
    try:
        left, right = pair
    except (TypeError, ValueError) as exc:
        raise TypeError("UFM pair keys must be two atomic numbers") from exc
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
           for value in (left, right)):
        raise ValueError("UFM pair keys must contain positive integer atomic numbers")
    return tuple(sorted((int(left), int(right))))


class UFMForceModel(ForceModel):
    """Evaluate an explicit multi-species Uhlenbeck--Ford pair potential."""

    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()
    geometry_only = True

    def __init__(self, neighbor_list, pair_parameters: Mapping):
        super().__init__()
        if not isinstance(pair_parameters, Mapping):
            raise TypeError("pair_parameters must be a mapping")
        if not pair_parameters:
            raise ValueError("pair_parameters must not be empty")
        parameters = {}
        for pair, value in pair_parameters.items():
            key = _pair_key(pair)
            if key in parameters:
                raise ValueError(f"duplicate UFM pair parameters for {key}")
            if not isinstance(value, UFMParameter):
                raise TypeError("UFM values must be UFMParameter instances")
            parameters[key] = value
        self.cutoff = max(value.cutoff for value in parameters.values())
        if neighbor_list is not None:
            self._validate_neighbor_contract(neighbor_list)
        self.neighbor_list = neighbor_list
        self.pair_parameters = MappingProxyType(parameters)
        self._species_snapshot = None

    def checkpoint_identity(self):
        return {
            "pairs": [[list(pair), params.epsilon, params.sigma, params.cutoff, params.shifted]
                      for pair, params in sorted(self.pair_parameters.items())],
            "cutoff": self.cutoff,
            "neighbors": neighbor_identity(self.neighbor_list),
        }

    def _validate_neighbor_contract(self, neighbor_list):
        if getattr(neighbor_list, "list_type", None) != "half":
            raise ValueError("UFMForceModel requires a half neighbor list")
        try:
            neighbor_cutoff = float(neighbor_list.cutoff)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("UFM neighbor list must declare a finite cutoff") from exc
        if not math.isfinite(neighbor_cutoff) or neighbor_cutoff < self.cutoff:
            raise ValueError(
                f"UFM neighbor cutoff {neighbor_cutoff!r} does not cover "
                f"the physical cutoff {self.cutoff}"
            )

    def _validate_state_species(self, state):
        """Reject a state whose species have no explicit pair parameters.

        The species set is static across an ordinary trajectory, so the exact
        snapshot avoids re-scanning and downloading atomic numbers every step.
        """
        numbers = getattr(state, "atomic_number", None)
        if not isinstance(numbers, cp.ndarray) or numbers.shape != (state.N,):
            raise ValueError("state.atomic_number must be a CuPy array with shape (N,)")
        positions = state.r
        if numbers.dtype.kind not in "iu" or numbers.device.id != positions.device.id:
            raise ValueError("Atomic numbers must be integer values on the state device")
        fields = ("atomic_number",)
        if isinstance(self._species_snapshot, InputSnapshot) and self._species_snapshot.matches(
                state, None, fields, (), ()):
            return
        self._species_snapshot = None
        species = tuple(int(value) for value in cp.asnumpy(cp.unique(numbers)))
        missing = [
            (left, right)
            for index, left in enumerate(species)
            for right in species[index:]
            if (left, right) not in self.pair_parameters
        ]
        if missing:
            raise KeyError(f"missing UFM parameters for atomic-number pair {missing[0]}")
        self._species_snapshot = InputSnapshot(state, None, fields, (), ())

    def neighbor_request(self):
        return NeighborRequest(self.cutoff, "half")

    def cache_parameter_key(self):
        parameters = tuple(
            (pair, value.epsilon, value.sigma, value.cutoff, value.shifted)
            for pair, value in sorted(self.pair_parameters.items())
        )
        return parameters, neighbor_parameter_key(self.neighbor_list)

    def compute(self, state, context, properties=None):
        try:
            self._compute(state, context, properties)
        except BaseException:
            self.invalidate_results()
            raise

    def _compute(self, state, context, properties):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        if self.neighbor_list is None:
            raise ValueError("UFMForceModel requires a bound half neighbor list")
        self._validate_neighbor_contract(self.neighbor_list)
        self._validate_state_species(state)

        packet = self.neighbor_list.find_neighbor(state)
        from ..neighbors.shared import NeighborView
        from ..neighbors.verlet_cuda_neighbor import VerletCudaNeighborList
        checked_view = type(self.neighbor_list) is NeighborView
        idx_i, idx_j, offsets = validate_neighbor_packet(
            packet, state, consumer="UFM", checked_internal=checked_view,
        )
        # Built-in search and shared views already certify their image topology.
        # An arbitrary provider's list_type label alone does not do so.
        if type(self.neighbor_list) not in (NeighborView, VerletCudaNeighborList):
            validate_external_half_images(idx_i, idx_j, offsets, state,
                                          consumer="UFM")

        need_energy = POTENTIAL_ENERGY in properties
        need_forces = FORCES in properties
        need_virial = VIRIAL in properties
        energy = cp.zeros((), dtype=cp.float64) if need_energy else None
        forces = cp.zeros_like(state.r, dtype=cp.float64) if need_forces else None
        virial = cp.zeros((3, 3), dtype=cp.float64) if need_virial else None

        if idx_i.size:
            displacement = state.r[idx_i] - (state.r[idx_j] + offsets)
            distance2 = cp.sum(displacement * displacement, axis=1)

            # The common single-parameter case avoids allocating three arrays
            # over the complete (potentially large) half neighbor list.
            if len(self.pair_parameters) == 1:
                parameter = next(iter(self.pair_parameters.values()))
                # Species validation proved that a one-parameter state has only
                # this homoelement pair; no per-edge species gather is needed.
                selected = cp.flatnonzero(distance2 < parameter.cutoff**2)
                epsilon = parameter.epsilon
                sigma2_inv = 1.0 / (parameter.sigma**2)
                offset = (-epsilon * math.log(-math.expm1(
                    -parameter.cutoff**2 * sigma2_inv)) if parameter.shifted else 0.0)
            else:
                zi = state.atomic_number[idx_i]
                zj = state.atomic_number[idx_j]
                pair_epsilon = cp.zeros(idx_i.size, dtype=cp.float64)
                inverse_sigma2 = cp.zeros(idx_i.size, dtype=cp.float64)
                pair_offset = (cp.zeros(idx_i.size, dtype=cp.float64)
                               if need_energy and any(p.shifted for p in self.pair_parameters.values())
                               else None)
                active = cp.zeros(idx_i.size, dtype=cp.bool_)
                for (left, right), parameter in sorted(self.pair_parameters.items()):
                    pair_mask = ((zi == left) & (zj == right))
                    if left != right:
                        pair_mask |= (zi == right) & (zj == left)
                    pair_active = pair_mask & (distance2 < parameter.cutoff**2)
                    pair_epsilon[pair_active] = parameter.epsilon
                    inverse_sigma2[pair_active] = 1.0 / (parameter.sigma**2)
                    if pair_offset is not None and parameter.shifted:
                        pair_offset[pair_active] = (-parameter.epsilon * math.log(
                            -math.expm1(-(parameter.cutoff / parameter.sigma)**2)))
                    active |= pair_active
                selected = cp.flatnonzero(active)
                epsilon = pair_epsilon[selected]
                sigma2_inv = inverse_sigma2[selected]
                offset = pair_offset[selected] if pair_offset is not None else None

            if selected.size:
                r2 = distance2[selected]
                if bool(cp.any(r2 == 0.0)):
                    raise FloatingPointError("UFM energy diverges for overlapping atoms")
                q = r2 * sigma2_inv
                if need_energy:
                    energy -= cp.sum(epsilon * cp.log(-cp.expm1(-q)))
                    if len(self.pair_parameters) == 1:
                        energy -= selected.size * offset
                    elif offset is not None:
                        energy -= cp.sum(offset)
                if need_forces or need_virial:
                    factor = 2.0 * epsilon * sigma2_inv / cp.expm1(q)
                    pair_force = displacement[selected] * factor[:, None]
                    if need_forces:
                        cp.add.at(forces, idx_i[selected], pair_force)
                        cp.add.at(forces, idx_j[selected], -pair_force)
                    if need_virial:
                        virial += cp.einsum("ni,nj->ij", displacement[selected], pair_force)

        if need_energy:
            self.results[POTENTIAL_ENERGY] = energy
        if need_forces:
            self.results[FORCES] = forces
        if need_virial:
            self.results[VIRIAL] = virial


__all__ = ["UFMParameter", "UFMForceModel"]
