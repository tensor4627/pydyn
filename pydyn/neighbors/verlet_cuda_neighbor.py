"""Single-GPU Verlet lists with LAMMPS-style skin and explicit image topology."""

from __future__ import annotations

import math
import numbers

import cupy as cp
import numpy as np

from ._cell_list import build_candidates, smallest_stretch
from ._candidate_sort import sort_candidate_rows
from ._image_kernels import image_geometry
from ._state_checks import scan_state, reduce_status
from ._lammps_rebuild import corner_motion, single_image_cell, displacement_expired


class VerletCudaNeighborList:
    """Cache a full ``cutoff + skin`` graph, filter current FP64 geometry.

    Supports general right-handed cells, mixed PBC, periodic self images,
    wrapped/unwrapped input, and changing cells or atom counts. Integer images
    produce Cartesian offsets from the *current* cell.

    ``every/delay/check`` control scheduled rebuilds. ``safety_check=True`` also
    checks otherwise ineligible steps and overrides delays before interactions
    can be missed. False explicitly selects unchecked LAMMPS-like intervals.
    Without explicit ``step``, the schedule counts neighbor queries.

    Default ``cell_policy='lammps'`` subtracts box-corner motion from skin, then
    checks atom motion in the image chosen at rebuild. Small/mixed-PBC cells
    fall back to the affine bound to protect multiple images.
    ``cell_policy='deformation'`` uses a conservative affine stretch/nonaffine
    displacement bound; ``'rebuild'`` rebuilds on any cell change. These options
    do not change integrator restrictions. MN is never a truncation limit.
    """
    csr_ordered = True

    def __init__(self, N, MN, cutoff, skin=0.15, *, every=1, delay=0,
                 check=True, safety_check=True, cell_policy="lammps",
                 list_type="full"):
        for name, value, minimum in (("N", N, 1), ("MN", MN, 1),
                                     ("every", every, 1), ("delay", delay, 0)):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        cutoff, skin = float(cutoff), float(skin)
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be a positive finite number")
        if not math.isfinite(skin) or skin < 0 or not math.isfinite(cutoff + skin):
            raise ValueError("skin must be finite and nonnegative; cutoff + skin must be finite")
        if delay % every:
            raise ValueError("delay must be zero or a multiple of every")
        if not isinstance(check, bool) or not isinstance(safety_check, bool):
            raise ValueError("check and safety_check must be bool")
        if cell_policy not in ("lammps", "deformation", "rebuild"):
            raise ValueError("cell_policy must be 'lammps', 'deformation' or 'rebuild'")
        if list_type not in ("full", "half"):
            raise ValueError("list_type must be 'full' or 'half'")
        self.N, self._capacity = int(N), int(MN)
        self._cutoff, self._skin = cutoff, skin
        self.every, self.delay = int(every), int(delay)
        self.check, self.safety_check = check, safety_check
        self.cell_policy, self.list_type = cell_policy, list_type
        self._reference_r = None
        self._reference_box = None
        self._reference_numbers = None
        self._reference_pbc = None
        self._idx_i = self._idx_j = self._images = None
        self._device = None
        self._last_step = self._build_step = None
        self._pending_reason = "initial"
        self.rebuild_count = self.reuse_count = 0
        self.safety_rebuild_count = 0
        self.last_edge_count = self.candidate_edge_count = 0
        self.last_rebuild_reason = None
        self.rebuild_reasons = {}
        self.last_image_shifts = None
        self._checked_box_gpu = None
        self._checked_box = None
        self._candidate_rows = None

    @property
    def cutoff(self):
        return self._cutoff

    @property
    def skin(self):
        return self._skin

    @property
    def capacity(self):
        """High-water per-atom candidate count, at least the initial MN."""
        return self._capacity

    def invalidate(self, reason="explicit"):
        """Force a rebuild on the next query, e.g. after a restart or sorting."""
        self._reference_r = None
        self._pending_reason = str(reason)

    def _validate_state(self, state):
        if not isinstance(state.N, numbers.Integral) or state.N < 1 or state.N > np.iinfo(np.int32).max:
            raise ValueError("state.N must be a positive int32-sized atom count")
        for value, shape, name in ((state.r, (state.N, 3), "r"),
                                   (state.box, (3, 3), "box"),
                                   (state.atomic_number, (state.N,), "atomic_number")):
            if not isinstance(value, cp.ndarray) or value.shape != shape:
                raise ValueError(f"state.{name} must be a CuPy array with shape {shape}")
            if value.device.id != cp.cuda.runtime.getDevice():
                raise ValueError("State arrays must share the current CUDA device")
        if state.r.dtype.kind != "f" or state.box.dtype.kind != "f":
            raise ValueError("Positions and cell must have floating dtype")
        if state.atomic_number.dtype.kind not in "iu":
            raise ValueError("Atomic numbers must have integer dtype")
        r = cp.ascontiguousarray(state.r, dtype=cp.float64)
        h = cp.ascontiguousarray(state.box, dtype=cp.float64)
        have_cell = self._checked_box_gpu is not None and self._checked_box_gpu.device.id == r.device.id
        have_ref = (self._reference_r is not None and self.N == state.N and self._device == r.device.id
                    and self._reference_numbers.dtype == state.atomic_number.dtype)
        guard = 64*np.finfo(float).eps*max(self.cutoff+self.skin,
                    np.abs(self._reference_box).max() if have_ref else 1., 1.)
        remaining = (self.cutoff + self.skin) - self.cutoff
        threshold2 = max(0., (remaining-guard)/2)**2
        flags = scan_state(r, h, self._checked_box_gpu if have_cell else h,
                           self._reference_r if have_ref else r, state.atomic_number,
                           self._reference_numbers if have_ref else state.atomic_number,
                           have_cell, have_ref, threshold2, size=state.N)
        self._scan_flags = int(reduce_status(flags))
        self._scan_has_reference = have_ref
        if self._scan_flags & 1:
            raise ValueError("Geometry must be finite")
        pbc = np.asarray(cp.asnumpy(state.pbc) if isinstance(state.pbc, cp.ndarray) else state.pbc, dtype=bool)
        if pbc.shape != (3,):
            raise ValueError("state.pbc must have shape (3,)")
        if self._scan_flags & 8:
            box = cp.asnumpy(h)
            det = np.linalg.det(box)
            if not np.isfinite(det) or det <= 0 or np.linalg.cond(box) > 1e12:
                raise ValueError("Cell must be finite, right-handed and well-conditioned")
            self._checked_box_gpu, self._checked_box = h.copy(), box
        else:
            box = self._checked_box
        return r, h, box, pbc

    def _reason(self, state, r, h, box, pbc, step):
        if self._reference_r is None:
            return self._pending_reason
        if self._device != r.device.id:
            return "device"
        if state.N != self.N:
            return "atom_count"
        if not np.array_equal(pbc, self._reference_pbc):
            return "pbc"
        if not self._scan_has_reference or self._scan_flags & 2:
            return "species"
        changed_box = not np.array_equal(box, self._reference_box)
        if changed_box and self.cell_policy == "rebuild":
            return "cell"
        if self.skin == 0:
            return "zero_skin"
        age = step - self._build_step
        eligible = age >= self.delay and age % self.every == 0
        if eligible and not self.check:
            return "scheduled"
        if not eligible and not self.safety_check:
            return None
        if changed_box and self.cell_policy == "lammps":
            # The elementary corner rule bounds shifts from one periodic cell.
            # Preserve the proven affine bound for small/multiple-image cells.
            radius = self.cutoff + self.skin
            guard = 64*np.finfo(float).eps*max(radius, np.abs(box).max(), self._roundoff_scale, 1.)
            if ((pbc.all() or not pbc.any()) and self._reference_single_image
                    and single_image_cell(box, pbc, radius+guard)):
                remaining = self.skin - (corner_motion(self._reference_box, box) if pbc.any() else 0.)
                expired = remaining <= guard or bool(displacement_expired(
                    r, self._reference_r, self._reference_winding, h, self._reference_h,
                    max(0., (remaining-guard)/2)**2, size=state.N).any())
                if expired:
                    if not eligible:
                        self.safety_rebuild_count += 1
                    return "deformation"
                return None
        stretch = 1.
        reference = self._reference_r
        if changed_box:
            stretch, deformation = smallest_stretch(self._reference_box, box)
            reference = reference @ cp.asarray(deformation)
        # |vF| >= sigma_min(F)|v|. Two nonaffine displacements can shorten a
        # vector by at most 2*dmax; all omitted vectors originally exceed Rn.
        remaining = stretch * (self.cutoff + self.skin) - self.cutoff
        guard = 64 * np.finfo(float).eps * max(self.cutoff + self.skin, np.abs(box).max(), 1.)
        if remaining <= guard:
            expired = True
        elif not changed_box:
            expired = bool(self._scan_flags & 4)
        else:
            dr = r - reference
            expired = bool(cp.any(cp.sum(dr * dr, axis=1) >= ((remaining - guard) / 2) ** 2))
        if expired:
            if not eligible:
                self.safety_rebuild_count += 1
            return "deformation" if changed_box else "displacement"
        return None

    def _rebuild(self, state, r, h, box, pbc, step, reason):
        scale = max(float(cp.max(cp.abs(r))), float(np.abs(box).max()), self.cutoff + self.skin, 1.)
        guard = 64 * np.finfo(float).eps * scale
        radius = np.nextafter(self.cutoff + self.skin + guard, np.inf)
        if not math.isfinite(radius * radius):
            raise ValueError("Neighbor radius squared is not representable in float64")
        i, j, images, maximum, winding = build_candidates(r, h, box, pbc, radius)
        # Canonical topology order is reused until the next rebuild. Consumers
        # can form CSR without sorting the full edge list on every MD step.
        i, j, images, rows = sort_candidate_rows(i, j, images, state.N, maximum)
        self._idx_i, self._idx_j, self._images = i, j, images
        self._candidate_rows = rows
        self._reference_r = r.copy()
        self._reference_h = h.copy()
        self._reference_winding = winding
        self._roundoff_scale = scale
        self._reference_single_image = single_image_cell(box, pbc, radius)
        self._reference_box, self._reference_pbc = box.copy(), pbc.copy()
        self._reference_numbers = state.atomic_number.copy()
        self._device, self.N = r.device.id, int(state.N)
        self._capacity = max(self._capacity, int(maximum))
        self._build_step = step
        self.candidate_edge_count = int(i.size)
        self.candidate_max_neighbors = int(maximum)
        self.rebuild_count += 1
        self.last_rebuild_reason = reason
        self.rebuild_reasons[reason] = self.rebuild_reasons.get(reason, 0) + 1

    def find_neighbor(self, state, *, step=None, cutoff=None, list_type=None, with_distances=False):
        """Return independent int32 i/j and FP64 Cartesian offsets.

        A smaller cutoff or half list selects a view of the master graph.
        Half-list consumers must accumulate both endpoints; HotPP and pyGAS
        require full lists. ``last_image_shifts`` holds int64 shifts of this view.
        """
        view_cutoff = self.cutoff if cutoff is None else float(cutoff)
        view_type = self.list_type if list_type is None else list_type
        if not math.isfinite(view_cutoff) or not 0 < view_cutoff <= self.cutoff:
            raise ValueError("View cutoff must be positive and <= master cutoff")
        if view_type not in ("full", "half"):
            raise ValueError("list_type must be 'full' or 'half'")
        r, h = self.prepare_candidates(state, step=step)
        return self._filter_candidates(r, h, view_cutoff, view_type, with_distances)

    def prepare_candidates(self, state, *, step=None):
        """Validate/update topology without materializing a filtered edge view."""
        if step is None:
            step = 0 if self._last_step is None else self._last_step + 1
        if isinstance(step, bool) or not isinstance(step, numbers.Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if self._last_step is not None and step < self._last_step:
            self.invalidate("step_reset")
        r, h, box, pbc = self._validate_state(state)
        # Metadata of this refresh, distinct from the older rebuild reference.
        self.validated_box, self.validated_pbc = box, pbc
        reason = self._reason(state, r, h, box, pbc, step)
        if reason is not None:
            self._rebuild(state, r, h, box, pbc, step, reason)
        else:
            self.reuse_count += 1
        self._last_step = int(step)
        return r, h

    def candidate_csr(self):
        """Borrow full candidate CSR and integer images, stable until rebuild."""
        if self._reference_r is None:
            raise RuntimeError("Prepare the candidate graph before borrowing CSR")
        if self._candidate_rows is None:
            self._candidate_rows = cp.searchsorted(self._idx_i, cp.arange(self.N+1, dtype=cp.int32)).astype(cp.int64)
        return self._idx_j, self._candidate_rows, self._images, max(1, self.candidate_max_neighbors)

    def _filter_candidates(self, r, h, view_cutoff, view_type, with_distances):
        active, x, y, z, distance2 = image_geometry(
            r, h, self._idx_i, self._idx_j, self._images,
            view_cutoff ** 2, view_type == "half", size=self._idx_i.size)
        selected = cp.flatnonzero(active)
        self.last_distance2 = distance2[selected] if with_distances else None
        self.last_image_shifts = self._images[selected]
        result = (self._idx_i[selected], self._idx_j[selected],
                  cp.stack((x[selected], y[selected], z[selected]), axis=1))
        self.last_edge_count = int(selected.size)
        return result


__all__ = ["VerletCudaNeighborList"]

# Definition-time identities for the private batched candidate consumer.
_BATCH_DEFINITION = {name: value for name, value in vars(VerletCudaNeighborList).items()
                     if callable(value) or isinstance(value, property)}
