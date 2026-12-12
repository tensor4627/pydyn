"""Landau--Heisenberg reference Hamiltonian for variable-length spins."""

from typing import List, Optional

import cupy as cp
import numpy as np

from .base import ForceModel
from .checkpoint import neighbor_identity
from .cache import GEOMETRY_FIELDS, neighbor_parameter_key
from .heisenberg_force import HeisenbergForceModel
from .properties import MAGNETIC_ENERGY, MAGNETIC_FORCES
from ..state import CanonicalSpinExtension


class LandauHeisenbergForceModel(ForceModel):
    """Compute Landau onsite and Heisenberg exchange magnetic forces.

    The Hamiltonian is

    ``H = sum_i (a |S_i|^2 / 2 + b |S_i|^4 / 4)
    - J sum_<i,j> S_i . S_j``.

    Spins are the full Cartesian coordinates stored by
    :class:`CanonicalSpinExtension`, rather than normalized directions.

    With ``neighbor_list=None``, exchange uses the Heisenberg model's simple
    fallback, which supports only non-periodic systems or sufficiently large
    axis-aligned orthorhombic periodic cells.  Pass a capable neighbor list for
    triclinic cells, small periodic cells, or periodic self images.
    """

    implemented_properties = [MAGNETIC_FORCES, MAGNETIC_ENERGY]

    def __init__(
        self,
        a: float = 1.0,
        b: float = 0.0,
        J: float = 0.0,
        cutoff: float = 3.0,
        neighbor_list=None,
    ):
        super().__init__()
        self.a = a
        self.b = b
        self.J = J
        self.cutoff = cutoff
        self.neighbor_list = neighbor_list
        self._topology_cache = None
        self._adjacency_cache = None

    def checkpoint_identity(self):
        return {"a": self.a, "b": self.b, "J": self.J, "cutoff": self.cutoff,
                "neighbors": neighbor_identity(self.neighbor_list)}

    def compute(self, state, context, properties: Optional[List[str]] = None):
        """Compute requested magnetic energy and forces from full spins."""
        spin = state.get_extension("spin", required=True)
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError(
                "LandauHeisenbergForceModel requires CanonicalSpinExtension"
            )
        spin.validate_atom_count(state.N)

        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return

        spins = spin.spins
        norm2 = cp.sum(spins**2, axis=1)
        energy = cp.sum(0.5 * self.a * norm2 + 0.25 * self.b * norm2**2)
        magnetic_forces = -(self.a + self.b * norm2)[:, None] * spins

        if self.J != 0:
            idx_i, idx_j = self._neighbor_pairs(state)
            if len(idx_i) > 0:
                energy -= self.J * cp.sum(spins[idx_i] * spins[idx_j])
                cp.add.at(magnetic_forces, idx_i, self.J * spins[idx_j])
                cp.add.at(magnetic_forces, idx_j, self.J * spins[idx_i])

        self.results[MAGNETIC_FORCES] = magnetic_forces
        self.results[MAGNETIC_ENERGY] = energy

    cache_state_fields = GEOMETRY_FIELDS | {"spin.spins"}
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return (self.a, self.b, self.J, self.cutoff, neighbor_parameter_key(self.neighbor_list))

    def delta_energy(self, state, proposal, context, property_name):
        """Return the exact local magnetic energy difference for one spin.

        The current state must still contain the old spin. Unsupported
        proposal domains and properties deliberately select the caller's
        full-energy fallback by returning ``None``.
        """
        if property_name != MAGNETIC_ENERGY:
            return None
        metadata = getattr(proposal, "metadata", {})
        if metadata.get("domain") != "canonical_spin":
            return None
        if getattr(proposal, "status", None) != "pending":
            raise RuntimeError(
                "Landau--Heisenberg delta_energy requires a pending proposal"
            )

        spin = state.get_extension("spin", required=True)
        if not isinstance(spin, CanonicalSpinExtension):
            return None
        if spin.spins is None or spin.spins.shape != (state.N, 3):
            raise ValueError(
                "canonical spin coordinates must have shape (state.N, 3)"
            )

        try:
            site = int(metadata["site"])
            old_spin = cp.asarray(metadata["old_spin"])
            new_spin = cp.asarray(metadata["new_spin"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "canonical_spin proposal metadata requires site, old_spin, "
                "and new_spin"
            ) from exc
        if site < 0 or site >= state.N:
            raise ValueError("canonical_spin proposal site is out of range")
        if old_spin.shape != (3,) or new_spin.shape != (3,):
            raise ValueError("old_spin and new_spin must have shape (3,)")
        if not bool(cp.array_equal(spin.spins[site], old_spin)):
            raise ValueError(
                "canonical_spin proposal old_spin does not match current state"
            )

        old_norm2 = cp.dot(old_spin, old_spin)
        new_norm2 = cp.dot(new_spin, new_spin)
        delta = (
            0.5 * self.a * (new_norm2 - old_norm2)
            + 0.25 * self.b * (new_norm2**2 - old_norm2**2)
        )

        if self.J != 0:
            adjacency, self_counts = self._site_adjacency(state)
            delta_spin = new_spin - old_spin
            exchange_delta = self_counts[site] * (new_norm2 - old_norm2)
            site_neighbors = adjacency[site]
            if site_neighbors.size > 0:
                exchange_delta = exchange_delta + cp.sum(
                    spin.spins[site_neighbors] * delta_spin
                )
            delta -= self.J * exchange_delta

        return float(delta)

    @staticmethod
    def _optional_array_equal(left, right):
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(cp.asarray(left), cp.asarray(right)))

    def _neighbor_pairs(self, state):
        """Return Heisenberg-compatible unique undirected neighbor pairs.

        The pair topology depends on N, pbc, positions, cell, cutoff, and the
        neighbor-list object; it is cached and rebuilt only when one of those
        inputs changes, so repeated calls (for example one per Monte Carlo
        attempt) do not rerun the neighbor search.
        """
        cache = self._topology_cache
        if cache is not None and self._topology_matches(state, cache):
            return cache[7], cache[8]

        if self.neighbor_list is not None:
            raw_i, raw_j, offsets = self.neighbor_list.find_neighbor(state)
            displacements = state.r[raw_j] - state.r[raw_i] + offsets
            mask = cp.linalg.norm(displacements, axis=1) < self.cutoff
            idx_i, idx_j = HeisenbergForceModel._unique_undirected_pairs(
                raw_i[mask], raw_j[mask], offsets[mask]
            )
        else:
            raw_i, raw_j = HeisenbergForceModel._build_simple_neighbor_list(
                self, state
            )
            idx_i, idx_j = HeisenbergForceModel._unique_undirected_pairs(
                raw_i, raw_j
            )

        self._topology_cache = (
            state.N,
            None if state.pbc is None else cp.asarray(state.pbc).copy(),
            None if state.r is None else cp.asarray(state.r).copy(),
            None if state.box is None else cp.asarray(state.box).copy(),
            self.cutoff,
            self._neighbor_list_cutoff(self.neighbor_list),
            self.neighbor_list,
            cp.asarray(idx_i).copy(),
            cp.asarray(idx_j).copy(),
        )
        self._adjacency_cache = None
        return self._topology_cache[7], self._topology_cache[8]

    @staticmethod
    def _neighbor_list_cutoff(neighbor_list):
        if neighbor_list is None:
            return None
        return getattr(neighbor_list, "cutoff", getattr(neighbor_list, "rc", None))

    def _topology_matches(self, state, cache):
        n, pbc, r, box, cutoff, nl_cutoff, neighbor_list, _, _ = cache
        return (
            state.N == n
            and self._optional_array_equal(state.pbc, pbc)
            and self._optional_array_equal(state.r, r)
            and self._optional_array_equal(state.box, box)
            and self.cutoff == cutoff
            and self._neighbor_list_cutoff(self.neighbor_list) == nl_cutoff
            and self.neighbor_list is neighbor_list
        )

    def _site_adjacency(self, state):
        """Return per-site neighbor indices and periodic self-pair counts.

        Built once from the cached pair topology; a site paired with itself
        through periodic images contributes to its self-pair count instead.
        """
        idx_i, idx_j = self._neighbor_pairs(state)
        if self._adjacency_cache is not None:
            return self._adjacency_cache
        neighbors = [[] for _ in range(state.N)]
        self_counts = np.zeros(state.N, dtype=np.int64)
        for first, second in zip(cp.asnumpy(idx_i), cp.asnumpy(idx_j)):
            if first == second:
                self_counts[first] += 1
            else:
                neighbors[first].append(second)
                neighbors[second].append(first)
        self._adjacency_cache = (
            [cp.asarray(entries, dtype=cp.int64) for entries in neighbors],
            cp.asarray(self_counts),
        )
        return self._adjacency_cache
