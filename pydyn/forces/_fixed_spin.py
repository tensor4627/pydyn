"""Checked fixed-nominal-moment inputs shared by spin field providers."""

import cupy as cp

from ..state import SpinExtension


def fixed_spin_inputs(state, magnetic_mask=None):
    """Return fixed-spin storage and active sites without normalizing vectors.

    ``vector`` may be an off-sphere SIB intermediate. Nonmagnetic markers
    remain in the geometry and must have exactly zero nominal moment.
    """
    spin = state.get_extension("spin", required=True)
    if not isinstance(spin, SpinExtension):
        raise TypeError("This field provider requires fixed-moment SpinExtension")
    device = state.r.device.id
    for name, shape in (("vector", (state.N, 3)), ("magnitude", (state.N,)),
                        ("inv_magnitude", (state.N,))):
        value = getattr(spin, name)
        if (not isinstance(value, cp.ndarray) or value.shape != shape
                or value.dtype.kind != "f" or value.device.id != device
                or not bool(cp.isfinite(value).all())):
            raise ValueError(f"spin.{name} must be a finite floating array of shape {shape} on the state device")
    if bool(cp.any(spin.magnitude < 0)):
        raise ValueError("Nominal magnetic moments must be nonnegative")
    active = spin.magnitude > 0.01
    safe = cp.where(active, spin.magnitude, 1.0)
    expected_inverse = cp.where(active, 1.0 / safe, 0.0)
    if not bool(cp.array_equal(spin.inv_magnitude, expected_inverse)):
        raise ValueError("spin.inv_magnitude must match the fixed nominal moments")
    if magnetic_mask is not None:
        if (not isinstance(magnetic_mask, cp.ndarray)
                or magnetic_mask.dtype != cp.bool_
                or magnetic_mask.shape != (state.N,)
                or magnetic_mask.device.id != device):
            raise ValueError("magnetic_mask must be a boolean (N,) array on the state device")
        if not bool(cp.array_equal(magnetic_mask, active)):
            raise ValueError("magnetic_mask must match active nominal moments; markers need zero moments")
    if bool(cp.any(spin.magnitude[~active] != 0)) or bool(cp.any(spin.vector[~active] != 0)):
        raise ValueError("Nonmagnetic markers must have exactly zero moment and direction")
    return spin, active


def validate_spin_geometry(state):
    """Check geometry before building model inputs or indexing explicit bonds."""
    if not isinstance(state.r, cp.ndarray):
        raise ValueError("state.r must be a CuPy array")
    device = state.r.device.id
    for name, shape in (("r", (state.N, 3)), ("box", (3, 3))):
        value = getattr(state, name)
        if (not isinstance(value, cp.ndarray) or value.shape != shape
                or value.dtype != cp.float64 or value.device.id != device
                or not bool(cp.isfinite(value).all())):
            raise ValueError(f"state.{name} must be a finite FP64 array of shape {shape} on the state device")
    if (not isinstance(state.atomic_number, cp.ndarray)
            or state.atomic_number.shape != (state.N,)
            or state.atomic_number.dtype.kind not in "iu"
            or state.atomic_number.device.id != device):
        raise ValueError("atomic_number must be an integer (N,) array on the state device")
    if (not isinstance(state.pbc, cp.ndarray) or state.pbc.shape != (3,)
            or state.pbc.dtype != cp.bool_ or state.pbc.device.id != device):
        raise ValueError("pbc must be a boolean (3,) array on the state device")


def validate_spin_packet(packet, state):
    """Validate all owned output fields before publishing any of them."""
    from .properties import MAGNETIC_ENERGY, POTENTIAL_ENERGY

    for name, value in packet.items():
        shape = () if name in (MAGNETIC_ENERGY, POTENTIAL_ENERGY) else (state.N, 3)
        if (not isinstance(value, cp.ndarray) or value.shape != shape
                or value.dtype != cp.float64
                or value.device.id != state.r.device.id
                or not bool(cp.isfinite(value).all())):
            raise ValueError(f"Invalid {name}: expected finite FP64 {shape} on the state device")
