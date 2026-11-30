"""Internal validation shared by force routing and composition."""
from typing import Iterable, Optional

from ..protocols import ForceProviderLike
from .base import ForceModel
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def declared_properties(model: ForceProviderLike) -> Optional[set]:
    """Read instance/MRO declarations, ignoring ForceModel's placeholder."""
    if "implemented_properties" not in getattr(model, "__dict__", {}):
        for cls in type(model).__mro__:
            if "implemented_properties" in cls.__dict__:
                if cls is ForceModel:
                    return None
                break
        else:
            return None
    implemented = getattr(model, "implemented_properties", None)
    if implemented is None:
        return None
    return set(implemented)


def evaluate_provider(model, state, context, properties, *, fresh):
    """Evaluate one provider using the shared ordinary/fresh policy."""
    if not fresh:
        model.compute(state, context, properties=properties)
        return
    method = getattr(model, "compute_fresh", None)
    if callable(method):
        method(state, context, properties=properties)
        return
    invalidate = getattr(model, "invalidate_results", None)
    if not callable(invalidate):
        raise TypeError("Fresh evaluation requires compute_fresh or invalidate_results")
    invalidate()
    model.compute(state, context, properties=properties)


def validate_results(model: ForceProviderLike, properties: Iterable[str]) -> None:
    """Validate that a provider returned all explicitly requested results."""
    results = getattr(model, "results", None)
    if not isinstance(results, dict):
        raise TypeError(f"{model.__class__.__name__}.results must be a dictionary")
    missing = [prop for prop in properties if prop not in results]
    if missing:
        available = sorted(results)
        raise ValueError(
            f"{model.__class__.__name__} missing requested results: {missing}. "
            f"Available results: {available}"
        )


def validate_physical_result(value, property_name, state, *, provider_name,
                             check_finite=True):
    """Require one canonical FP64 physical value without eager backend imports."""
    import cupy as cp

    shapes = {
        POTENTIAL_ENERGY: (),
        FORCES: (state.N, 3),
        VIRIAL: (3, 3),
    }
    expected_shape = shapes[property_name]
    positions = getattr(state, "r", None)
    if not isinstance(positions, cp.ndarray) or positions.shape != (state.N, 3):
        raise ValueError("state.r must be a CuPy array with shape (N, 3)")
    if (not isinstance(value, cp.ndarray) or value.dtype != cp.float64
            or value.shape != expected_shape
            or value.device.id != positions.device.id
            or (check_finite and not bool(cp.isfinite(value).all()))):
        raise ValueError(
            f"{provider_name} result {property_name!r} must be a finite FP64 CuPy "
            f"array with shape {expected_shape} on the state device"
        )
    return value


def validate_physical_packet(results, properties, state, *, provider_name):
    """Check a complete packet with one current-stream finite-status readback."""
    import cupy as cp

    packet = {
        prop: validate_physical_result(results[prop], prop, state,
                                       provider_name=provider_name,
                                       check_finite=False)
        for prop in properties
    }
    if len(properties) == 1:
        valid = (bool(cp.isfinite(packet[properties[0]]).all()),)
    else:
        valid = cp.asnumpy(cp.stack([cp.isfinite(packet[prop]).all()
                                      for prop in properties]))
    for prop, good in zip(properties, valid):
        if not good:
            raise ValueError(
                f"{provider_name} result {prop!r} must be a finite FP64 CuPy "
                f"array with shape {packet[prop].shape} on the state device"
            )
    return packet


def validate_neighbor_packet(packet, state, *, consumer, checked_internal=False):
    """Validate the common ``(i, j, Cartesian offsets)`` neighbor packet."""
    import cupy as cp

    if not isinstance(packet, (tuple, list)) or len(packet) != 3:
        raise ValueError(f"{consumer} neighbor list must return (idx_i, idx_j, offsets)")
    idx_i, idx_j, offsets = packet
    positions = getattr(state, "r", None)
    if not isinstance(positions, cp.ndarray) or positions.shape != (state.N, 3):
        raise ValueError("state.r must be a CuPy array with shape (N, 3)")
    device = positions.device.id
    for indices, name in ((idx_i, "idx_i"), (idx_j, "idx_j")):
        if (not isinstance(indices, cp.ndarray) or indices.ndim != 1
                or indices.dtype.kind not in "iu" or indices.device.id != device):
            raise ValueError(
                f"{consumer} neighbor {name} must be a one-dimensional integer "
                "CuPy array on the state device"
            )
    if idx_i.shape != idx_j.shape:
        raise ValueError(f"{consumer} neighbor index arrays must have identical shapes")
    if (not isinstance(offsets, cp.ndarray) or offsets.shape != (idx_i.size, 3)
            or offsets.dtype != cp.float64 or offsets.device.id != device):
        raise ValueError(
            f"{consumer} neighbor offsets must be an FP64 CuPy array with shape "
            "(edges, 3) on the state device"
        )
    if not checked_internal and idx_i.size and bool(cp.any(
            (idx_i < 0) | (idx_i >= state.N) | (idx_j < 0) | (idx_j >= state.N))):
        raise ValueError(f"{consumer} neighbor indices are outside the state atom range")
    if not checked_internal and offsets.size and not bool(cp.isfinite(offsets).all()):
        raise ValueError(f"{consumer} neighbor offsets must be finite")
    return idx_i, idx_j, offsets


def validate_external_half_images(idx_i, idx_j, offsets, state, *, consumer):
    """Check images and physical edge uniqueness from an unknown half provider."""
    import cupy as cp

    if not idx_i.size:
        return
    box = state.box
    pbc = cp.asarray(state.pbc, dtype=cp.bool_)
    images = cp.rint(offsets @ cp.linalg.pinv(box))
    reconstructed = images @ box
    tolerance = (128 * cp.finfo(cp.float64).eps *
                 max(1.0, float(cp.max(cp.abs(box))),
                     float(cp.max(cp.abs(offsets)))))
    if bool(cp.any(cp.abs(offsets - reconstructed) > tolerance)) or bool(
            cp.any(images[:, ~pbc] != 0)):
        raise ValueError(f"{consumer} neighbor offsets are not periodic cell images")

    # Use integer image identities for topology. Two valid providers can
    # reconstruct the same cell image with slightly different FP64 offsets.
    if bool(cp.any(cp.abs(images) >= 2**62)):
        raise ValueError(f"{consumer} neighbor images exceed signed integer range")
    images = images.astype(cp.int64)
    left = cp.minimum(idx_i, idx_j)
    right = cp.maximum(idx_i, idx_j)
    canonical = cp.where((idx_i > idx_j)[:, None], -images, images)
    first_sign = cp.where(canonical[:, 0] != 0, cp.sign(canonical[:, 0]),
                          cp.where(canonical[:, 1] != 0, cp.sign(canonical[:, 1]),
                                   cp.sign(canonical[:, 2])))
    canonical = cp.where(((idx_i == idx_j) & (first_sign < 0))[:, None],
                         -canonical, canonical)
    if bool(cp.any((idx_i == idx_j) & cp.all(canonical == 0, axis=1))):
        raise ValueError(f"{consumer} neighbor list contains a zero-image self edge")
    keys = cp.stack((canonical[:, 2], canonical[:, 1], canonical[:, 0],
                     right, left))
    order = cp.lexsort(keys)
    sorted_left, sorted_right, sorted_images = left[order], right[order], canonical[order]
    duplicates = ((sorted_left[1:] == sorted_left[:-1]) &
                  (sorted_right[1:] == sorted_right[:-1]) &
                  cp.all(sorted_images[1:] == sorted_images[:-1], axis=1))
    if bool(cp.any(duplicates)):
        raise ValueError(f"{consumer} half neighbor list contains duplicate image edges")
