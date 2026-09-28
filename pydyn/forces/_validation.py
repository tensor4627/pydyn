"""Internal validation for physical force providers."""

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
