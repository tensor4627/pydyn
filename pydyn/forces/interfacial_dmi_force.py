"""Explicit-half-bond interfacial DMI reference Hamiltonian."""

import math

import cupy as cp

from .base import ForceModel
from .cache import GEOMETRY_FIELDS
from ._fixed_spin import fixed_spin_inputs, validate_spin_geometry, validate_spin_packet
from .properties import MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES


class InterfacialDMIForceModel(ForceModel):
    """Evaluate ``-sum_half[J*s_i.s_j + D_ij.(s_i x s_j)]``.

    ``bonds`` has shape (M,2); ``images`` are integer cell shifts from i to j,
    so r_ij = r_j-r_i + images @ box. Each physical image bond occurs once.
    Reversing a bond requires reversing its image and D vector. Supply either
    explicit ``d_vectors`` (eV, M by 3), or polar ``normals`` (3, or M by 3).
    Normals are normalized and D_ij = D0 * (normal_ij x rhat_ij) is refreshed
    from the current geometry. Connectivity is explicit and has no cutoff.

    Spins use the fixed nominal moments: s=m/mu even off the unit sphere.
    Outputs are magnetic_energy (eV), magnetic_forces (eV/mu_B) and
    spin_torques=mu*magnetic_forces (eV). No atomic force/virial is supplied.
    All constructor arrays are independently copied. Nonmagnetic mask rows
    must have zero nominal moments and retain their original geometry.
    """

    implemented_properties = [MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES]
    cache_state_fields = GEOMETRY_FIELDS | {"spin.vector", "spin.magnitude", "spin.inv_magnitude"}
    cache_context_fields = frozenset()

    def __init__(self, bonds, *, images=None, d_vectors=None, normals=None,
                 J=0.001, D0=0.00055, magnetic_mask=None):
        super().__init__()
        if (d_vectors is None) == (normals is None):
            raise ValueError("Provide exactly one of d_vectors or normals")
        self.bonds = self._integers(bonds, "bonds", 2)
        self.images = (cp.zeros((len(self.bonds), 3), dtype=cp.int64)
                       if images is None else self._integers(images, "images", 3))
        self.d_vectors = None if d_vectors is None else cp.array(d_vectors, dtype=cp.float64, copy=True)
        self.normals = None if normals is None else cp.array(normals, dtype=cp.float64, copy=True)
        self.magnetic_mask = None if magnetic_mask is None else cp.array(magnetic_mask, copy=True)
        self.J, self.D0 = float(J), float(D0)

    def checkpoint_identity(self):
        fields = ("bonds", "images", "d_vectors", "normals", "magnetic_mask")
        arrays = {name: None if (array := getattr(self, name)) is None else cp.asnumpy(array)
                  for name in fields}
        return {"J": self.J, "D0": self.D0, **arrays}

    @staticmethod
    def _integers(value, name, width):
        value = cp.asarray(value)
        if value.ndim != 2 or value.shape[1] != width or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer (M,{width}) array")
        if bool(cp.any(value >= 2**62)) or (value.dtype.kind == "i" and bool(cp.any(value <= -(2**62)))):
            raise ValueError(f"{name} exceeds the supported signed integer range")
        return value.astype(cp.int64, copy=True)

    def cache_parameter_key(self):
        return (self.J, self.D0, self.bonds, self.images, self.d_vectors,
                self.normals, self.magnetic_mask)

    def _validate_bonds(self, state):
        device = state.r.device.id
        for value, width, name in ((self.bonds, 2, "bonds"), (self.images, 3, "images")):
            if (not isinstance(value, cp.ndarray) or value.ndim != 2
                    or value.shape[1] != width or value.dtype != cp.int64
                    or value.device.id != device):
                raise ValueError(f"{name} must be a signed int64 array on the state device")
            if bool(cp.any((value <= -(2**62)) | (value >= 2**62))):
                raise ValueError(f"{name} exceeds the supported signed integer range")
        if len(self.images) != len(self.bonds):
            raise ValueError("images must have one row per bond")
        if bool(cp.any((self.bonds < 0) | (self.bonds >= state.N))):
            raise ValueError("Bond index is outside the state atom range")
        if bool(cp.any(self.images[:, ~state.pbc] != 0)):
            raise ValueError("Bond images require a periodic axis")
        if not len(self.bonds):
            return
        i, j = self.bonds.T
        same = i == j
        first = cp.where(self.images[:, 0] != 0, self.images[:, 0],
                         cp.where(self.images[:, 1] != 0, self.images[:, 1], self.images[:, 2]))
        if bool(cp.any(same & (first == 0))):
            raise ValueError("A zero-image self bond is invalid")
        reverse = (i > j) | (same & (first < 0))
        keys = cp.concatenate((cp.minimum(i, j)[:, None], cp.maximum(i, j)[:, None],
                               cp.where(reverse[:, None], -self.images, self.images)), axis=1)
        if len(cp.unique(keys, axis=0)) != len(keys):
            raise ValueError("Duplicate half bond (including reversed periodic images)")

    def _current_d(self, state):
        if not math.isfinite(self.J) or not math.isfinite(self.D0):
            raise ValueError("J and D0 must be finite")
        value = self.d_vectors if self.d_vectors is not None else self.normals
        if (not isinstance(value, cp.ndarray) or value.dtype != cp.float64
                or value.device.id != state.r.device.id
                or not bool(cp.isfinite(value).all())):
            raise ValueError("D vectors/normals must be finite FP64 arrays on the state device")
        if self.d_vectors is not None:
            if self.normals is not None or value.shape != (len(self.bonds), 3):
                raise ValueError("d_vectors must have shape (M,3), without normals")
            return value
        if value.shape not in ((3,), (len(self.bonds), 3)):
            raise ValueError("normals must have shape (3,) or (M,3)")
        norm = cp.linalg.norm(value, axis=-1, keepdims=True)
        if bool(cp.any(norm == 0)) or not bool(cp.isfinite(norm).all()):
            raise ValueError("Normals must have finite nonzero lengths")
        i, j = self.bonds.T
        displacement = state.r[j] - state.r[i] + self.images @ state.box
        length = cp.linalg.norm(displacement, axis=1, keepdims=True)
        if bool(cp.any(length == 0)) or not bool(cp.isfinite(length).all()):
            raise ValueError("Normal-derived D requires finite nonzero bond lengths")
        return self.D0 * cp.cross(value / norm, displacement / length)

    def compute(self, state, context, properties=None):
        # Validate before cache lookup, also for public in-place mutations.
        try:
            self._compute(state, context, properties)
        except BaseException:
            self.invalidate_results()
            raise

    def _compute(self, state, context, properties):
        validate_spin_geometry(state)
        spin, active = fixed_spin_inputs(state, self.magnetic_mask)
        self._validate_bonds(state)
        d = self._current_d(state)
        properties = self.resolve_properties(properties)
        if set(properties) - set(self.implemented_properties):
            raise ValueError("Unsupported DMI property request")
        _, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        i, j = self.bonds.T
        keep = active[i] & active[j]
        i, j, d = i[keep], j[keep], d[keep]
        si, sj = spin.vector[i], spin.vector[j]
        energy = -cp.sum(self.J * cp.sum(si * sj, axis=1) + cp.sum(d * cp.cross(si, sj), axis=1))
        field = cp.zeros((state.N, 3), dtype=cp.float64)
        cp.add.at(field, i, self.J * sj + cp.cross(sj, d))
        cp.add.at(field, j, self.J * si + cp.cross(d, si))
        packet = {MAGNETIC_ENERGY: energy,
                  MAGNETIC_FORCES: field * spin.inv_magnitude[:, None],
                  SPIN_TORQUES: field}
        validate_spin_packet(packet, state)
        self.results.update(packet)
