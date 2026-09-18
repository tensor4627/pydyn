"""PLUMED-compatible OPES bias procedures and fixed-capacity state helpers.

The classes in this module deliberately use a different dictionary ABI from
``MetaDProcedure``.  OPES kernels are mutable, compressed objects and cannot be
represented faithfully by the append-only ``cv_traj``/``bias_traj`` history
used by the legacy GASMD/MetaD route.

The numerical update order follows PLUMED's ``OPES_METAD`` implementation:
the bias is evaluated from the old state, the first update is skipped,
adaptive-width statistics are updated every MD step, and a kernel is added on
``PACE`` only after the current bias and reweighting factor are known.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


OPES_STATE_VERSION = 1
OPES_SCALAR_SIZE = 14


def _as_float_tensor(value, size: int, default: float = 0.0) -> torch.Tensor:
    if value is None:
        return torch.full((size,), float(default), dtype=torch.double)
    tensor = torch.as_tensor(value, dtype=torch.double).reshape(-1)
    if tensor.numel() == 1 and size != 1:
        tensor = tensor.repeat(size)
    if tensor.numel() != size:
        raise ValueError(f"Expected {size} values, got {tensor.numel()}.")
    return tensor


class OPESProcedure(torch.nn.Module):
    """Stateful OPES_METAD/OPES_METAD_EXPLORE procedure for GPU-Sampling.

    Subclasses implement :meth:`_cal_cv`.  Flooding models can additionally
    override :meth:`_cal_excluded_region`, :meth:`_cal_status`, and
    :meth:`_cal_committor` without changing the OPES state protocol.

    Configuration is read from ``dicts["OPES"]``.  Energies are in eV,
    temperature in K, CV widths in the CV's native units, and periodic bounds
    are given by ``periodic_min``/``periodic_max``.  Set both bounds equal for
    a non-periodic component.
    """

    def __init__(self, dicts: dict):
        super().__init__()
        settings = dicts.get("Settings", {})
        cfg = dicts.get("OPES", {})

        self.cv_size: int = int(settings.get("cv_size", cfg.get("cv_size", 1)))
        if self.cv_size <= 0:
            raise ValueError("OPES cv_size must be positive.")

        mode = str(cfg.get("mode", "METAD")).strip().upper()
        if mode in ("OPES_METAD", "CONVERGENCE"):
            mode = "METAD"
        if mode in ("OPES_METAD_EXPLORE", "EXPLORATION"):
            mode = "EXPLORE"
        if mode not in ("METAD", "EXPLORE"):
            raise ValueError("OPES mode must be METAD or EXPLORE.")
        self.explore: bool = mode == "EXPLORE"

        self.pace: int = int(cfg.get("pace", 500))
        if self.pace <= 0:
            raise ValueError("OPES pace must be positive.")

        temperature = float(cfg.get("temperature", cfg.get("temp", 300.0)))
        if temperature <= 0.0:
            raise ValueError("OPES temperature must be positive.")
        kb = float(cfg.get("kb", 8.617333262145e-5))
        kbt = kb * temperature
        barrier = float(cfg.get("barrier", 0.5))
        if barrier <= 0.0:
            raise ValueError("OPES barrier must be positive (in eV).")

        raw_biasfactor = cfg.get("bias_factor", cfg.get("biasfactor", None))
        if raw_biasfactor is None:
            biasfactor = barrier / kbt
        elif isinstance(raw_biasfactor, str) and raw_biasfactor.strip().lower() in ("inf", "infinity"):
            biasfactor = math.inf
        else:
            biasfactor = float(raw_biasfactor)
        if biasfactor <= 1.0:
            raise ValueError("OPES bias_factor must be greater than one.")
        if self.explore and math.isinf(biasfactor):
            raise ValueError("OPES EXPLORE does not support an infinite bias_factor.")

        if self.explore:
            bias_prefactor = biasfactor - 1.0
        elif math.isinf(biasfactor):
            bias_prefactor = 1.0
        else:
            bias_prefactor = 1.0 - 1.0 / biasfactor

        epsilon = float(cfg.get("epsilon", math.exp(-barrier / (bias_prefactor * kbt))))
        if epsilon <= 0.0 or not math.isfinite(epsilon):
            raise ValueError("OPES epsilon must be finite and greater than zero.")

        if "kernel_cutoff" in cfg:
            kernel_cutoff = float(cfg["kernel_cutoff"])
        elif self.explore:
            kernel_cutoff = math.sqrt(2.0 * barrier / kbt)
        else:
            kernel_cutoff = math.sqrt(2.0 * barrier / (bias_prefactor * kbt))
        if kernel_cutoff <= 0.0:
            raise ValueError("OPES kernel_cutoff must be positive.")

        compression_threshold = float(cfg.get("compression_threshold", 1.0))
        if compression_threshold < 0.0 or compression_threshold >= kernel_cutoff:
            raise ValueError("OPES compression_threshold must be non-negative and below kernel_cutoff.")

        sigma_cfg = cfg.get("sigma", "ADAPTIVE")
        adaptive = sigma_cfg is None or (
            isinstance(sigma_cfg, str) and sigma_cfg.strip().upper() == "ADAPTIVE"
        )
        if adaptive:
            if math.isinf(biasfactor):
                raise ValueError("Adaptive OPES sigma is incompatible with an infinite bias_factor.")
            sigma0 = torch.zeros((self.cv_size,), dtype=torch.double)
        else:
            sigma0 = _as_float_tensor(sigma_cfg, self.cv_size)
            if torch.any(sigma0 <= 0):
                raise ValueError("Every OPES sigma must be positive.")
            if self.explore:
                sigma0 = sigma0 * math.sqrt(biasfactor)

        sigma_min_cfg = cfg.get("sigma_min", None)
        has_sigma_min = sigma_min_cfg is not None
        sigma_min = _as_float_tensor(sigma_min_cfg, self.cv_size, 0.0)
        if torch.any(sigma_min < 0):
            raise ValueError("OPES sigma_min cannot be negative.")
        if not adaptive and has_sigma_min and torch.any(sigma_min > sigma0):
            raise ValueError("OPES sigma_min cannot exceed the initial sigma.")

        periodic_min = _as_float_tensor(cfg.get("periodic_min", None), self.cv_size, 0.0)
        periodic_max = _as_float_tensor(cfg.get("periodic_max", None), self.cv_size, 0.0)
        period = periodic_max - periodic_min
        if torch.any(period < 0):
            raise ValueError("Each periodic_max must be >= periodic_min.")

        self.adaptive_sigma: bool = bool(adaptive)
        self.adaptive_sigma_stride: int = int(cfg.get("adaptive_sigma_stride", 10 * self.pace))
        if self.adaptive_sigma and self.adaptive_sigma_stride < self.pace:
            raise ValueError("adaptive_sigma_stride must be at least PACE.")
        if not self.adaptive_sigma and "adaptive_sigma_stride" in cfg:
            raise ValueError("adaptive_sigma_stride requires sigma=ADAPTIVE.")
        self.fixed_sigma: bool = bool(cfg.get("fixed_sigma", False))
        self.recursive_merge: bool = bool(cfg.get("recursive_merge", True))
        self.no_zed: bool = bool(cfg.get("no_zed", False))
        # PLUMED exposes CALC_WORK as an opt-in diagnostic.
        self.calc_work: bool = bool(cfg.get("calc_work", False))
        self.has_sigma_min: bool = bool(has_sigma_min)

        self.kbt: float = float(kbt)
        self.barrier: float = float(barrier)
        self.biasfactor: float = float(biasfactor)
        self.bias_prefactor: float = float(bias_prefactor)
        self.epsilon: float = float(epsilon)
        self.cutoff2: float = float(kernel_cutoff * kernel_cutoff)
        self.val_at_cutoff: float = float(math.exp(-0.5 * self.cutoff2))
        self.threshold2: float = float(compression_threshold * compression_threshold)

        self.register_buffer("sigma0_init", sigma0)
        self.register_buffer("sigma_min", sigma_min)
        self.register_buffer("periodic_min", periodic_min)
        self.register_buffer("period", period)
        scalar_metadata = torch.tensor(
            [
                float(OPES_STATE_VERSION),
                float(self.cv_size),
                float(self.pace),
                self.kbt,
                self.barrier,
                self.biasfactor,
                self.bias_prefactor,
                self.epsilon,
                math.sqrt(self.cutoff2),
                math.sqrt(self.threshold2),
                1.0 if self.explore else 0.0,
                1.0 if self.adaptive_sigma else 0.0,
                1.0 if self.fixed_sigma else 0.0,
                1.0 if self.no_zed else 0.0,
                1.0 if self.recursive_merge else 0.0,
                1.0 if self.calc_work else 0.0,
                float(self.adaptive_sigma_stride),
                1.0 if self.has_sigma_min else 0.0,
            ],
            dtype=torch.double,
        )
        # A checkpoint is compatible only when every algorithmic/scientific
        # option that changes state evolution is identical.  The first 18
        # values are scalar settings, followed by four cv_size vectors:
        # sigma0, sigma_min, periodic_min, and period.
        self.register_buffer(
            "opes_metadata",
            torch.cat(
                (
                    scalar_metadata,
                    sigma0,
                    sigma_min,
                    periodic_min,
                    period,
                )
            ),
        )
        self.register_buffer(
            "reschedule_idx", torch.tensor([0, 4, 8, 1, 2, 5, 3, 6, 7], dtype=torch.long)
        )

    def _cal_cv(
        self, pos: torch.Tensor, cell: torch.Tensor, side_array: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def _cal_extra_bias(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv: torch.Tensor,
    ) -> torch.Tensor:
        return cv.sum() * 0.0

    def _cal_excluded_region(self, cv: torch.Tensor) -> torch.Tensor:
        return cv.sum() * 0.0

    def _cal_status(self, cv: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), dtype=torch.int64, device=cv.device)

    def _cal_committor(self, cv: torch.Tensor) -> torch.Tensor:
        return torch.zeros((1,), dtype=cv.dtype, device=cv.device)

    @torch.jit.export
    def evaluate_cv(
        self, pos: torch.Tensor, cell: torch.Tensor, side_array: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the ordered CV vector without bias/state side effects."""
        return self._cal_cv(pos, cell, side_array.to(torch.int64)).reshape(-1)

    @torch.jit.export
    def initialize_state(self, capacity: int) -> Dict[str, torch.Tensor]:
        """Create a complete state dictionary on the model's device/dtype."""
        if capacity <= 0:
            raise ValueError("OPES kernel capacity must be positive.")
        ref = self.sigma0_init
        centers = ref.new_zeros((capacity, self.cv_size))
        sigmas = ref.new_zeros((capacity, self.cv_size))
        heights = ref.new_zeros((capacity,))
        scalars = ref.new_zeros((14,))
        initial_sum = self.epsilon ** self.bias_prefactor
        if self.no_zed:
            initial_sum = 1.0
        scalars[0] = 0.0  # nker
        scalars[1] = 1.0  # PLUMED counter starts at one
        scalars[2] = initial_sum
        scalars[3] = initial_sum * initial_sum
        scalars[4] = 1.0  # Zed
        scalars[5] = 1.0 if self.explore else initial_sum  # KDEnorm
        scalars[6] = self.kbt * math.log(initial_sum)
        scalars[7] = (1.0 + initial_sum) ** 2 / (1.0 + initial_sum * initial_sum)
        scalars[8] = 0.0  # accumulated work
        scalars[9] = 0.0  # adaptive counter
        scalars[10] = 1.0  # first update flag
        scalars[11] = 0.0  # total deposited kernels, before compression
        scalars[12] = 0.0  # capacity exceeded flag
        scalars[13] = 1.0
        return {
            "opes_kernel_centers": centers,
            "opes_kernel_sigmas": sigmas,
            "opes_kernel_heights": heights,
            "opes_state_scalars": scalars,
            "opes_sigma0": self.sigma0_init.clone(),
            "opes_av_cv": ref.new_zeros((self.cv_size,)),
            "opes_av_m2": ref.new_zeros((self.cv_size,)),
            "opes_state_metadata": self.opes_metadata.clone(),
        }

    def _periodic_delta(self, value: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        period = self.period.to(device=value.device, dtype=value.dtype)
        active = period > 0.0
        safe_period = torch.where(active, period, torch.ones_like(period))
        raw = value - center
        wrapped = raw - safe_period * torch.round(raw / safe_period)
        return torch.where(active, wrapped, raw)

    def _wrap(self, value: torch.Tensor) -> torch.Tensor:
        period = self.period.to(device=value.device, dtype=value.dtype)
        lower = self.periodic_min.to(device=value.device, dtype=value.dtype)
        active = period > 0.0
        safe_period = torch.where(active, period, torch.ones_like(period))
        wrapped = lower + torch.remainder(value - lower, safe_period)
        return torch.where(active, wrapped, value)

    @staticmethod
    def _periodic_delta_explicit(
        value: torch.Tensor, center: torch.Tensor, period: torch.Tensor
    ) -> torch.Tensor:
        period = period.to(device=value.device, dtype=value.dtype)
        active = period > 0.0
        safe_period = torch.where(active, period, torch.ones_like(period))
        raw = value - center
        wrapped = raw - safe_period * torch.round(raw / safe_period)
        return torch.where(active, wrapped, raw)

    @staticmethod
    def _wrap_explicit(
        value: torch.Tensor, lower: torch.Tensor, period: torch.Tensor
    ) -> torch.Tensor:
        period = period.to(device=value.device, dtype=value.dtype)
        lower = lower.to(device=value.device, dtype=value.dtype)
        active = period > 0.0
        safe_period = torch.where(active, period, torch.ones_like(period))
        wrapped = lower + torch.remainder(value - lower, safe_period)
        return torch.where(active, wrapped, value)

    def _kernel_sum(
        self,
        cv: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        nker: int,
        kde_norm: torch.Tensor,
    ) -> torch.Tensor:
        if nker == 0:
            return cv.sum() * 0.0
        active_centers = centers[:nker, :]
        active_sigmas = sigmas[:nker, :]
        active_heights = heights[:nker]
        delta = self._periodic_delta(cv.unsqueeze(0), active_centers)
        norm2 = torch.sum((delta / active_sigmas) ** 2, dim=1)
        exp_value = torch.exp(-0.5 * norm2)
        raw_value = active_heights * (exp_value - self.val_at_cutoff)
        mask = norm2 < self.cutoff2
        raw_value = torch.where(mask, raw_value, torch.zeros_like(raw_value))

        # PLUMED accumulates dK/ds = -(delta/sigma^2) * K for the shifted,
        # truncated kernel.  The detach correction preserves that exact force
        # convention while returning the documented shifted-kernel value.
        surrogate = active_heights * (exp_value + 0.5 * self.val_at_cutoff * norm2)
        surrogate = torch.where(mask, surrogate, torch.zeros_like(surrogate))
        kernel_value = raw_value.detach() + surrogate - surrogate.detach()
        return torch.sum(kernel_value) / kde_norm

    def _pair_probability_sum(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        nker: int,
    ) -> torch.Tensor:
        if nker == 0:
            return heights.sum() * 0.0
        c = centers[:nker, :]
        s = sigmas[:nker, :]
        h = heights[:nker]
        # target center is the first axis; source kernel is the second axis.
        delta = self._periodic_delta(c.unsqueeze(1), c.unsqueeze(0))
        norm2 = torch.sum((delta / s.unsqueeze(0)) ** 2, dim=2)
        values = h.unsqueeze(0) * (torch.exp(-0.5 * norm2) - self.val_at_cutoff)
        values = torch.where(norm2 < self.cutoff2, values, torch.zeros_like(values))
        return torch.sum(values)

    def _kernel_sum_tensor(
        self,
        cv: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        nker: torch.Tensor,
        kde_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Fixed-capacity masked kernel sum used only by torch.export."""
        indices = torch.arange(centers.shape[0], device=cv.device)
        active = indices < nker.to(torch.int64)
        safe_sigmas = torch.where(active.unsqueeze(1), sigmas, torch.ones_like(sigmas))
        delta = self._periodic_delta(cv.unsqueeze(0), centers)
        norm2 = torch.sum((delta / safe_sigmas) ** 2, dim=1)
        exp_value = torch.exp(-0.5 * norm2)
        inside = torch.logical_and(active, norm2 < self.cutoff2)
        raw = heights * (exp_value - self.val_at_cutoff)
        raw = torch.where(inside, raw, torch.zeros_like(raw))
        surrogate = heights * (exp_value + 0.5 * self.val_at_cutoff * norm2)
        surrogate = torch.where(inside, surrogate, torch.zeros_like(surrogate))
        value = raw.detach() + surrogate - surrogate.detach()
        return torch.sum(value) / kde_norm

    def _pair_probability_sum_tensor(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        nker: torch.Tensor,
    ) -> torch.Tensor:
        capacity = centers.shape[0]
        indices = torch.arange(capacity, device=centers.device)
        active = indices < nker.to(torch.int64)
        safe_sigmas = torch.where(active.unsqueeze(1), sigmas, torch.ones_like(sigmas))
        delta = self._periodic_delta(centers.unsqueeze(1), centers.unsqueeze(0))
        norm2 = torch.sum((delta / safe_sigmas.unsqueeze(0)) ** 2, dim=2)
        pair_active = torch.logical_and(active.unsqueeze(1), active.unsqueeze(0))
        inside = torch.logical_and(pair_active, norm2 < self.cutoff2)
        values = heights.unsqueeze(0) * (torch.exp(-0.5 * norm2) - self.val_at_cutoff)
        return torch.sum(torch.where(inside, values, torch.zeros_like(values)))

    @staticmethod
    def _set_scalar_tensor(
        scalars: torch.Tensor, index: int, value: torch.Tensor
    ) -> torch.Tensor:
        locations = torch.arange(scalars.shape[0], device=scalars.device) == index
        return torch.where(locations, value.to(scalars), scalars)

    def _nearest_mergeable_tensor(
        self,
        giver_center: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        nker: torch.Tensor,
        excluded_index: torch.Tensor,
        period: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        capacity = centers.shape[0]
        indices = torch.arange(capacity, device=centers.device)
        active = indices < nker.to(torch.int64)
        not_excluded = indices != excluded_index.to(torch.int64)
        usable = torch.logical_and(active, not_excluded)
        safe_sigmas = torch.where(usable.unsqueeze(1), sigmas, torch.ones_like(sigmas))
        delta = self._periodic_delta_explicit(
            giver_center.unsqueeze(0), centers, period
        )
        norm2 = torch.sum((delta / safe_sigmas) ** 2, dim=1)
        sentinel = torch.full_like(norm2, self.threshold2)
        candidates = torch.where(usable, norm2, sentinel)
        minimum, index = torch.min(candidates, dim=0)
        if self.threshold2 > 0.0:
            mergeable = minimum < self.threshold2
        else:
            mergeable = torch.zeros((), dtype=torch.bool, device=centers.device)
        return index, mergeable

    def _merge_at_tensor(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        taker: torch.Tensor,
        giver_center: torch.Tensor,
        giver_sigma: torch.Tensor,
        giver_height: torch.Tensor,
        period: torch.Tensor,
        periodic_min: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        capacity = centers.shape[0]
        indices = torch.arange(capacity, device=centers.device)
        taker_index = taker.to(torch.int64).reshape(1)
        row = indices == taker_index.reshape(())
        h1 = heights.index_select(0, taker_index).reshape(())
        total = h1 + giver_height
        c1 = centers.index_select(0, taker_index).reshape(-1)
        c1_unwrapped = giver_center + self._periodic_delta_explicit(
            c1, giver_center, period
        )
        merged_center_unwrapped = (h1 * c1_unwrapped + giver_height * giver_center) / total
        taker_sigma = sigmas.index_select(0, taker_index).reshape(-1)
        second1 = h1 * (taker_sigma**2 + c1_unwrapped**2)
        second2 = giver_height * (giver_sigma**2 + giver_center**2)
        variance = (second1 + second2) / total - merged_center_unwrapped**2
        merged_center = self._wrap_explicit(
            merged_center_unwrapped, periodic_min, period
        )
        merged_sigma = torch.sqrt(torch.clamp(variance, min=1.0e-24))
        centers = torch.where(row.unsqueeze(1), merged_center.unsqueeze(0), centers)
        sigmas = torch.where(row.unsqueeze(1), merged_sigma.unsqueeze(0), sigmas)
        heights = torch.where(row, total, heights)
        return centers, sigmas, heights

    def _remove_kernel_tensor(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        giver: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        capacity = centers.shape[0]
        indices = torch.arange(capacity, device=centers.device)
        source = torch.where(indices >= giver.to(torch.int64), indices + 1, indices)
        source = torch.clamp(source, max=capacity - 1)
        shifted_centers = centers.index_select(0, source)
        shifted_sigmas = sigmas.index_select(0, source)
        shifted_heights = heights.index_select(0, source)
        keep = indices < capacity - 1
        return (
            torch.where(keep.unsqueeze(1), shifted_centers, torch.zeros_like(centers)),
            torch.where(keep.unsqueeze(1), shifted_sigmas, torch.zeros_like(sigmas)),
            torch.where(keep, shifted_heights, torch.zeros_like(heights)),
        )

    def _add_and_compress_tensor(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        nker: torch.Tensor,
        center: torch.Tensor,
        sigma: torch.Tensor,
        height: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        capacity = centers.shape[0]
        indices = torch.arange(capacity, device=centers.device)
        taker, mergeable = self._nearest_mergeable_tensor(
            center,
            centers,
            sigmas,
            nker,
            torch.full((), -1, device=centers.device, dtype=torch.int64),
            self.period,
        )
        merged = self._merge_at_tensor(
            centers,
            sigmas,
            heights,
            taker,
            center,
            sigma,
            height,
            self.period,
            self.periodic_min,
        )
        centers = torch.where(mergeable, merged[0], centers)
        sigmas = torch.where(mergeable, merged[1], sigmas)
        heights = torch.where(mergeable, merged[2], heights)
        can_append = torch.logical_and(torch.logical_not(mergeable), nker < capacity)
        append_row = indices == nker.to(torch.int64)
        centers = torch.where(
            torch.logical_and(can_append, append_row).unsqueeze(1),
            self._wrap(center).unsqueeze(0),
            centers,
        )
        sigmas = torch.where(
            torch.logical_and(can_append, append_row).unsqueeze(1),
            sigma.unsqueeze(0),
            sigmas,
        )
        heights = torch.where(
            torch.logical_and(can_append, append_row), height, heights
        )
        nker = nker + can_append.to(nker.dtype)
        merges = mergeable.to(nker.dtype)
        capacity_exceeded = torch.logical_and(
            torch.logical_not(mergeable), torch.logical_not(can_append)
        )

        if self.recursive_merge:
            loop_index = torch.zeros((), dtype=torch.int64, device=centers.device)
            loop_active = mergeable
            giver = taker.to(torch.int64)

            def condition(index, active, c, s, h, nk, g, merge_count, p, pmin):
                del c, s, h, nk, g, merge_count, p, pmin
                return torch.logical_and(index < capacity, active)

            def body(index, active, c, s, h, nk, g, merge_count, p, pmin):
                giver_center = c.index_select(0, g.reshape(1)).reshape(-1)
                candidate, can_merge = self._nearest_mergeable_tensor(
                    giver_center, c, s, nk, g, p
                )
                can_merge = torch.logical_and(active, can_merge)
                low = torch.minimum(candidate, g)
                high = torch.maximum(candidate, g)
                merged_state = self._merge_at_tensor(
                    c,
                    s,
                    h,
                    low,
                    c.index_select(0, high.reshape(1)).reshape(-1),
                    s.index_select(0, high.reshape(1)).reshape(-1),
                    h.index_select(0, high.reshape(1)).reshape(()),
                    p,
                    pmin,
                )
                removed_state = self._remove_kernel_tensor(
                    merged_state[0], merged_state[1], merged_state[2], high
                )
                c = torch.where(can_merge, removed_state[0], c)
                s = torch.where(can_merge, removed_state[1], s)
                h = torch.where(can_merge, removed_state[2], h)
                nk = nk - can_merge.to(nk.dtype)
                merge_count = merge_count + can_merge.to(merge_count.dtype)
                return (
                    index + 1,
                    can_merge,
                    c,
                    s,
                    h,
                    nk,
                    low,
                    merge_count,
                    p.clone(),
                    pmin.clone(),
                )

            (
                loop_index,
                loop_active,
                centers,
                sigmas,
                heights,
                nker,
                giver,
                merges,
                carried_period,
                carried_periodic_min,
            ) = torch.while_loop(
                condition,
                body,
                (
                    loop_index,
                    loop_active,
                    centers,
                    sigmas,
                    heights,
                    nker,
                    giver,
                    merges,
                    self.period,
                    self.periodic_min,
                ),
            )
        return centers, sigmas, heights, nker, merges, capacity_exceeded.to(nker.dtype)

    def _merge_pair(
        self,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        taker: int,
        giver_center: torch.Tensor,
        giver_sigma: torch.Tensor,
        giver_height: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = heights[taker]
        h2 = giver_height
        total = h1 + h2
        c1 = centers[taker, :]
        # Unwrap the taker center to the periodic image nearest the giver.
        c1_unwrapped = giver_center + self._periodic_delta(c1, giver_center)
        merged_center_unwrapped = (h1 * c1_unwrapped + h2 * giver_center) / total
        second1 = h1 * (sigmas[taker, :] ** 2 + c1_unwrapped ** 2)
        second2 = h2 * (giver_sigma ** 2 + giver_center ** 2)
        variance = (second1 + second2) / total - merged_center_unwrapped ** 2
        centers[taker, :] = self._wrap(merged_center_unwrapped)
        sigmas[taker, :] = torch.sqrt(torch.clamp(variance, min=1.0e-24))
        heights[taker] = total
        return centers, sigmas, heights

    def _nearest_mergeable(
        self,
        giver_center: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        nker: int,
        excluded_index: int,
    ) -> int:
        if nker == 0 or self.threshold2 == 0.0:
            return nker
        delta = self._periodic_delta(giver_center.unsqueeze(0), centers[:nker, :])
        norm2 = torch.sum((delta / sigmas[:nker, :]) ** 2, dim=1)
        if excluded_index >= 0 and excluded_index < nker:
            mask = torch.arange(nker, device=norm2.device) == excluded_index
            norm2 = torch.where(mask, torch.full_like(norm2, self.threshold2), norm2)
        min_value, min_index = torch.min(norm2, dim=0)
        if float(min_value.item()) < self.threshold2:
            return int(min_index.item())
        return nker

    def _add_and_compress(
        self,
        centers_in: torch.Tensor,
        sigmas_in: torch.Tensor,
        heights_in: torch.Tensor,
        nker: int,
        center: torch.Tensor,
        sigma: torch.Tensor,
        height: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        centers = centers_in.clone()
        sigmas = sigmas_in.clone()
        heights = heights_in.clone()
        merges = 0
        capacity_exceeded = 0
        taker = self._nearest_mergeable(center, centers, sigmas, nker, -1)
        if taker < nker:
            centers, sigmas, heights = self._merge_pair(
                centers, sigmas, heights, taker, center, sigma, height
            )
            merges += 1
            if self.recursive_merge:
                giver = taker
                searching = True
                while searching:
                    taker2 = self._nearest_mergeable(
                        centers[giver, :], centers, sigmas, nker, giver
                    )
                    if taker2 >= nker:
                        searching = False
                    else:
                        if taker2 > giver:
                            temporary = taker2
                            taker2 = giver
                            giver = temporary
                        giver_center = centers[giver, :].clone()
                        giver_sigma = sigmas[giver, :].clone()
                        giver_height = heights[giver].clone()
                        centers, sigmas, heights = self._merge_pair(
                            centers,
                            sigmas,
                            heights,
                            taker2,
                            giver_center,
                            giver_sigma,
                            giver_height,
                        )
                        if giver < nker - 1:
                            centers[giver : nker - 1, :] = centers[giver + 1 : nker, :].clone()
                            sigmas[giver : nker - 1, :] = sigmas[giver + 1 : nker, :].clone()
                            heights[giver : nker - 1] = heights[giver + 1 : nker].clone()
                        centers[nker - 1, :] = 0.0
                        sigmas[nker - 1, :] = 0.0
                        heights[nker - 1] = 0.0
                        nker -= 1
                        giver = taker2
                        merges += 1
        else:
            if nker >= centers.shape[0]:
                capacity_exceeded = 1
            else:
                centers[nker, :] = self._wrap(center)
                sigmas[nker, :] = sigma
                heights[nker] = height
                nker += 1
        return centers, sigmas, heights, nker, merges, capacity_exceeded

    def _update_state_tensor(
        self,
        centers_in: torch.Tensor,
        sigmas_in: torch.Tensor,
        heights_in: torch.Tensor,
        scalars_in: torch.Tensor,
        sigma0_in: torch.Tensor,
        av_cv_in: torch.Tensor,
        av_m2_in: torch.Tensor,
        cv: torch.Tensor,
        current_bias: torch.Tensor,
        extra_bias: torch.Tensor,
        excluded: torch.Tensor,
        step: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Mask-driven OPES update with no Python scalar extraction."""
        centers = centers_in.clone()
        sigmas = sigmas_in.clone()
        heights = heights_in.clone()
        scalars = scalars_in.clone()
        sigma0 = sigma0_in.clone()
        av_cv = av_cv_in.clone()
        av_m2 = av_m2_in.clone()

        first_update = scalars[10] > 0.5
        scalars = self._set_scalar_tensor(
            scalars, 10, torch.where(first_update, scalars.new_zeros(()), scalars[10])
        )
        waiting = torch.zeros((), dtype=torch.bool, device=cv.device)
        if self.adaptive_sigma:
            adaptive_counter = scalars_in[9] + 1.0
            tau = torch.clamp(adaptive_counter, max=float(self.adaptive_sigma_stride))
            diff = self._periodic_delta(cv, av_cv)
            av_cv_candidate = self._wrap(av_cv + diff / torch.clamp(tau, min=1.0))
            av_m2_candidate = av_m2 + diff * self._periodic_delta(cv, av_cv_candidate)
            update_adaptive = torch.logical_not(first_update)
            av_cv = torch.where(update_adaptive, av_cv_candidate, av_cv)
            av_m2 = torch.where(update_adaptive, av_m2_candidate, av_m2)
            scalars = self._set_scalar_tensor(
                scalars,
                9,
                torch.where(update_adaptive, adaptive_counter, scalars_in[9]),
            )
            waiting = torch.logical_and(
                adaptive_counter < float(self.adaptive_sigma_stride),
                scalars_in[1] == 1.0,
            )
            waiting = torch.logical_and(update_adaptive, waiting)

        do_deposit = torch.logical_and(
            torch.logical_not(first_update), torch.logical_not(waiting)
        )
        do_deposit = torch.logical_and(
            do_deposit, torch.remainder(step.to(torch.int64), self.pace) == 0
        )
        do_deposit = torch.logical_and(do_deposit, excluded == 0.0)

        log_weight = (current_bias.detach() + extra_bias.detach()) / self.kbt
        raw_height = torch.exp(log_weight)
        sum_weights = scalars[2] + raw_height
        sum_weights2 = scalars[3] + raw_height * raw_height
        counter = scalars[1] + 1.0
        neff = (1.0 + sum_weights) ** 2 / (1.0 + sum_weights2)
        kde_norm = counter if self.explore else sum_weights
        kernel_height = torch.ones_like(raw_height) if self.explore else raw_height

        sigma = sigma0.clone()
        sigma0_candidate = sigma0.clone()
        av_m2_deposit = av_m2
        if self.adaptive_sigma:
            adaptive_counter_f = torch.clamp(scalars[9], min=1.0)
            factor = 1.0 if self.explore else self.biasfactor
            first_deposition = counter == 2.0
            if self.explore:
                av_m2_deposit = av_m2
            else:
                av_m2_deposit = torch.where(
                    first_deposition, av_m2 * self.biasfactor, av_m2
                )
            estimated = torch.sqrt(
                torch.clamp(
                    av_m2_deposit / adaptive_counter_f / factor, min=1.0e-24
                )
            )
            if self.has_sigma_min:
                estimated = torch.maximum(estimated, self.sigma_min.to(estimated))
            else:
                estimated = torch.clamp(estimated, min=1.0e-6)
            initial_sigma = torch.sqrt(
                torch.clamp(
                    av_m2_deposit / adaptive_counter_f / factor, min=1.0e-24
                )
            )
            if self.has_sigma_min:
                initial_sigma = torch.maximum(
                    initial_sigma, self.sigma_min.to(initial_sigma)
                )
            sigma0_candidate = torch.where(first_deposition, initial_sigma, sigma0)
            sigma = estimated

        if not self.fixed_sigma:
            size = counter if self.explore else neff
            rescaling = torch.pow(
                size * (float(self.cv_size) + 2.0) / 4.0,
                -1.0 / (4.0 + float(self.cv_size)),
            )
            sigma = sigma * rescaling
            if self.has_sigma_min:
                sigma = torch.maximum(sigma, self.sigma_min.to(sigma))

        safe_sigma = torch.clamp(sigma, min=1.0e-24)
        kernel_height = kernel_height * torch.prod(
            torch.clamp(sigma0_candidate, min=1.0e-24) / safe_sigma
        )
        nker = scalars[0]
        (
            proposed_centers,
            proposed_sigmas,
            proposed_heights,
            proposed_nker,
            merge_count,
            capacity_exceeded,
        ) = self._add_and_compress_tensor(
            centers, sigmas, heights, nker, cv, sigma, kernel_height
        )
        successful_deposit = torch.logical_and(do_deposit, capacity_exceeded == 0.0)
        failed_capacity = torch.logical_and(do_deposit, capacity_exceeded != 0.0)
        centers = torch.where(successful_deposit, proposed_centers, centers_in)
        sigmas = torch.where(successful_deposit, proposed_sigmas, sigmas_in)
        heights = torch.where(successful_deposit, proposed_heights, heights_in)
        sigma0 = torch.where(successful_deposit, sigma0_candidate, sigma0)
        av_m2 = torch.where(successful_deposit, av_m2_deposit, av_m2)

        proposed_scalars = scalars
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 0, proposed_nker)
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 1, counter)
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 2, sum_weights)
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 3, sum_weights2)
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 5, kde_norm)
        proposed_scalars = self._set_scalar_tensor(
            proposed_scalars, 6, self.kbt * torch.log(sum_weights / counter)
        )
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 7, neff)
        proposed_scalars = self._set_scalar_tensor(
            proposed_scalars, 11, scalars[11] + 1.0
        )
        proposed_scalars = self._set_scalar_tensor(
            proposed_scalars, 12, proposed_scalars.new_zeros(())
        )

        zed = torch.ones((), device=cv.device, dtype=cv.dtype)
        if not self.no_zed:
            pair_sum = self._pair_probability_sum_tensor(
                proposed_centers, proposed_sigmas, proposed_heights, proposed_nker
            )
            zed = pair_sum / kde_norm / torch.clamp(proposed_nker, min=1.0)
        proposed_scalars = self._set_scalar_tensor(proposed_scalars, 4, zed)
        if self.calc_work:
            probability_at_center = self._kernel_sum_tensor(
                cv,
                proposed_centers,
                proposed_sigmas,
                proposed_heights,
                proposed_nker,
                kde_norm,
            ).detach()
            new_bias = self.kbt * self.bias_prefactor * torch.log(
                probability_at_center / zed + self.epsilon
            )
            proposed_scalars = self._set_scalar_tensor(
                proposed_scalars,
                8,
                proposed_scalars[8] + new_bias - current_bias.detach(),
            )

        scalars = torch.where(successful_deposit, proposed_scalars, scalars)
        failed_scalars = self._set_scalar_tensor(
            scalars_in, 12, scalars_in.new_ones(())
        )
        scalars = torch.where(failed_capacity, failed_scalars, scalars)
        av_cv = torch.where(failed_capacity, av_cv_in, av_cv)
        av_m2 = torch.where(failed_capacity, av_m2_in, av_m2)
        sigma0 = torch.where(failed_capacity, sigma0_in, sigma0)

        deposited = successful_deposit.to(cv.dtype)
        merge_count = torch.where(
            successful_deposit, merge_count.to(cv.dtype), cv.new_zeros(())
        )
        last_height = torch.where(successful_deposit, kernel_height, cv.new_zeros(()))
        last_sigma = torch.where(successful_deposit, sigma, torch.zeros_like(sigma))
        return (
            centers,
            sigmas,
            heights,
            scalars,
            sigma0,
            av_cv,
            av_m2,
            deposited,
            merge_count,
            last_height,
            last_sigma,
        )

    def export_forward_values(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        centers: torch.Tensor,
        sigmas: torch.Tensor,
        heights: torch.Tensor,
        scalars: torch.Tensor,
        sigma0: torch.Tensor,
        av_cv: torch.Tensor,
        av_m2: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        cv = self._cal_cv(positions, cell, side_array.to(torch.int64)).reshape(-1)
        probability = self._kernel_sum_tensor(
            cv, centers, sigmas, heights, scalars[0], scalars[5]
        )
        bias = self.kbt * self.bias_prefactor * torch.log(
            probability / scalars[4] + self.epsilon
        )
        extra_bias = self._cal_extra_bias(positions, cell, side_array, cv)
        excluded = self._cal_excluded_region(cv)
        status = self._cal_status(cv)
        committor = self._cal_committor(cv).reshape(-1)
        updated = self._update_state_tensor(
            centers,
            sigmas,
            heights,
            scalars,
            sigma0,
            av_cv,
            av_m2,
            cv.detach(),
            bias.detach(),
            extra_bias.detach(),
            excluded.detach(),
            opes_step,
        )
        updated_scalars = updated[3]
        return (
            bias,
            updated[0],
            updated[1],
            updated[2],
            updated[3],
            updated[4],
            updated[5],
            updated[6],
            metadata,
            cv.detach(),
            probability.detach(),
            updated_scalars[6],
            updated_scalars[4],
            updated_scalars[7],
            updated_scalars[0],
            updated_scalars[8],
            updated[7],
            updated[8],
            updated[9],
            updated[10],
            ((bias.detach() + extra_bias.detach()) / self.kbt),
            extra_bias.detach().reshape(()),
            excluded.detach().reshape(()),
            status.detach().reshape(()).to(torch.int64),
            committor.detach(),
        )

    def _update_state(
        self,
        input_dicts: Dict[str, torch.Tensor],
        cv: torch.Tensor,
        current_bias: torch.Tensor,
        extra_bias: torch.Tensor,
        excluded: torch.Tensor,
        step: int,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        centers = input_dicts["opes_kernel_centers"]
        sigmas = input_dicts["opes_kernel_sigmas"]
        heights = input_dicts["opes_kernel_heights"]
        scalars = input_dicts["opes_state_scalars"].clone()
        sigma0 = input_dicts["opes_sigma0"].clone()
        av_cv = input_dicts["opes_av_cv"].clone()
        av_m2 = input_dicts["opes_av_m2"].clone()
        original_scalars = scalars.clone()
        original_sigma0 = sigma0.clone()
        original_av_cv = av_cv.clone()
        original_av_m2 = av_m2.clone()
        nker = int(scalars[0].item())

        deposited = cv.new_zeros(())
        merge_count = cv.new_zeros(())
        last_height = cv.new_zeros(())
        last_sigma = cv.new_zeros((self.cv_size,))

        if float(scalars[10].item()) > 0.5:
            scalars[10] = 0.0
        else:
            waiting_for_adaptive_sigma = False
            if self.adaptive_sigma:
                adaptive_counter = int(scalars[9].item()) + 1
                tau = adaptive_counter
                if tau > self.adaptive_sigma_stride:
                    tau = self.adaptive_sigma_stride
                diff = self._periodic_delta(cv, av_cv)
                av_cv = self._wrap(av_cv + diff / float(tau))
                av_m2 = av_m2 + diff * self._periodic_delta(cv, av_cv)
                scalars[9] = float(adaptive_counter)
                waiting_for_adaptive_sigma = (
                    adaptive_counter < self.adaptive_sigma_stride
                    and int(scalars[1].item()) == 1
                )

            do_deposit = (
                not waiting_for_adaptive_sigma
                and step % self.pace == 0
                and float(excluded.item()) == 0.0
            )
            if do_deposit:
                log_weight = (current_bias.detach() + extra_bias.detach()) / self.kbt
                raw_height = torch.exp(log_weight)
                sum_weights = scalars[2] + raw_height
                sum_weights2 = scalars[3] + raw_height * raw_height
                counter = scalars[1] + 1.0
                neff = (1.0 + sum_weights) ** 2 / (1.0 + sum_weights2)
                scalars[1] = counter
                scalars[2] = sum_weights
                scalars[3] = sum_weights2
                scalars[6] = self.kbt * torch.log(sum_weights / counter)
                scalars[7] = neff

                if self.explore:
                    kde_norm = counter
                    kernel_height = torch.ones_like(raw_height)
                else:
                    kde_norm = sum_weights
                    kernel_height = raw_height
                scalars[5] = kde_norm

                sigma = sigma0.clone()
                if self.adaptive_sigma:
                    adaptive_counter_f = scalars[9]
                    factor = 1.0 if self.explore else self.biasfactor
                    if int(counter.item()) == 2:
                        if not self.explore:
                            av_m2 = av_m2 * self.biasfactor
                        sigma0 = torch.sqrt(
                            torch.clamp(av_m2 / adaptive_counter_f / factor, min=1.0e-24)
                        )
                        if self.has_sigma_min:
                            sigma0 = torch.maximum(sigma0, self.sigma_min.to(sigma0))
                    sigma = torch.sqrt(
                        torch.clamp(av_m2 / adaptive_counter_f / factor, min=1.0e-24)
                    )
                    if self.has_sigma_min:
                        sigma = torch.maximum(sigma, self.sigma_min.to(sigma))
                    else:
                        sigma = torch.clamp(sigma, min=1.0e-6)

                if not self.fixed_sigma:
                    size = counter if self.explore else neff
                    rescaling = torch.pow(
                        size * (float(self.cv_size) + 2.0) / 4.0,
                        -1.0 / (4.0 + float(self.cv_size)),
                    )
                    sigma = sigma * rescaling
                    if self.has_sigma_min:
                        sigma = torch.maximum(sigma, self.sigma_min.to(sigma))

                kernel_height = kernel_height * torch.prod(sigma0 / sigma)
                (
                    centers,
                    sigmas,
                    heights,
                    nker,
                    merges,
                    capacity_exceeded,
                ) = self._add_and_compress(
                    centers, sigmas, heights, nker, cv, sigma, kernel_height
                )
                scalars[0] = float(nker)
                scalars[11] = scalars[11] + 1.0
                scalars[12] = float(capacity_exceeded)
                deposited = torch.ones((), device=cv.device, dtype=cv.dtype)
                merge_count = torch.full(
                    (), float(merges), device=cv.device, dtype=cv.dtype
                )
                last_height = kernel_height
                last_sigma = sigma

                if capacity_exceeded != 0:
                    # Preserve a retryable last-consistent state.  The C++
                    # runtime checkpoints it with this same step as the next
                    # evaluation; a larger capacity can then pad and retry it.
                    scalars = original_scalars
                    scalars[12] = 1.0
                    sigma0 = original_sigma0
                    av_cv = original_av_cv
                    av_m2 = original_av_m2
                    deposited = torch.zeros((), device=cv.device, dtype=cv.dtype)
                    merge_count = torch.zeros((), device=cv.device, dtype=cv.dtype)
                    last_height = torch.zeros((), device=cv.device, dtype=cv.dtype)
                    last_sigma = torch.zeros(
                        (self.cv_size,), device=cv.device, dtype=cv.dtype
                    )
                else:
                    if self.no_zed:
                        zed = torch.ones((), device=cv.device, dtype=cv.dtype)
                    else:
                        pair_sum = self._pair_probability_sum(
                            centers, sigmas, heights, nker
                        )
                        zed = pair_sum / kde_norm / float(nker)
                    scalars[4] = zed
                    if self.calc_work:
                        probability_at_center = self._kernel_sum(
                            cv, centers, sigmas, heights, nker, kde_norm
                        ).detach()
                        new_bias = self.kbt * self.bias_prefactor * torch.log(
                            probability_at_center / zed + self.epsilon
                        )
                        scalars[8] = scalars[8] + new_bias - current_bias.detach()

        state = {
            "opes_kernel_centers": centers,
            "opes_kernel_sigmas": sigmas,
            "opes_kernel_heights": heights,
            "opes_state_scalars": scalars,
            "opes_sigma0": sigma0,
            "opes_av_cv": av_cv,
            "opes_av_m2": av_m2,
            "opes_state_metadata": input_dicts["opes_state_metadata"],
        }
        return state, deposited, merge_count, last_height, last_sigma

    def forward(self, input_dicts: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        out_dtype = positions.dtype

        cv = self._cal_cv(positions, cell, side_array).reshape(-1)
        if cv.numel() != self.cv_size:
            raise RuntimeError("OPES _cal_cv output does not match configured cv_size.")
        centers = input_dicts["opes_kernel_centers"]
        sigmas = input_dicts["opes_kernel_sigmas"]
        heights = input_dicts["opes_kernel_heights"]
        scalars = input_dicts["opes_state_scalars"]
        nker = int(scalars[0].item())
        probability = self._kernel_sum(cv, centers, sigmas, heights, nker, scalars[5])
        zed = scalars[4]
        bias = self.kbt * self.bias_prefactor * torch.log(probability / zed + self.epsilon)
        extra_bias = self._cal_extra_bias(positions, cell, side_array, cv)
        excluded = self._cal_excluded_region(cv)
        status = self._cal_status(cv)
        committor = self._cal_committor(cv).reshape(-1)

        # Keep both gradient leaves connected even when a CV is independent
        # of positions or cell. TorchScript's C++ interpreter represents an
        # unused Tensor.grad as an undefined Tensor, for which the eager
        # Python ``is None`` guard is not reliable.
        bias_for_grad = bias + positions.sum() * 0.0 + cell.sum() * 0.0
        bias_for_grad.backward()
        if positions.grad is None:
            forces = torch.zeros_like(positions)
        else:
            forces = -positions.grad
        if cell.grad is None:
            virial = torch.zeros((9,), dtype=out_dtype, device=cell.device)
        else:
            virial = (cell.T @ (-cell.grad)).flatten()[self.reschedule_idx]

        step = int(input_dicts["opes_step"].item())
        state, deposited, merges, last_height, last_sigma = self._update_state(
            input_dicts,
            cv.detach(),
            bias.detach(),
            extra_bias.detach(),
            excluded.detach(),
            step,
        )
        for key, value in state.items():
            input_dicts[key] = value
        updated_scalars = state["opes_state_scalars"]
        input_dicts["cv_now"] = cv.detach().to(dtype=out_dtype)
        input_dicts["bias"] = bias.detach().to(dtype=out_dtype)
        input_dicts["forces"] = forces.to(dtype=out_dtype)
        input_dicts["virial"] = virial.to(dtype=out_dtype)
        input_dicts["opes_probability"] = probability.detach().to(dtype=out_dtype)
        input_dicts["opes_rct"] = updated_scalars[6].to(dtype=out_dtype)
        input_dicts["opes_zed"] = updated_scalars[4].to(dtype=out_dtype)
        input_dicts["opes_neff"] = updated_scalars[7].to(dtype=out_dtype)
        input_dicts["opes_nker"] = updated_scalars[0].to(dtype=out_dtype)
        input_dicts["opes_work"] = updated_scalars[8].to(dtype=out_dtype)
        input_dicts["opes_deposited"] = deposited.to(dtype=out_dtype)
        input_dicts["opes_merge_count"] = merges.to(dtype=out_dtype)
        input_dicts["opes_last_height"] = last_height.to(dtype=out_dtype)
        input_dicts["opes_last_sigma"] = last_sigma.to(dtype=out_dtype)
        input_dicts["opes_logweight"] = (
            (bias.detach() + extra_bias.detach()) / self.kbt
        ).to(dtype=out_dtype)
        input_dicts["opes_extra_bias"] = extra_bias.detach().reshape(()).to(dtype=out_dtype)
        input_dicts["opes_excluded"] = excluded.detach().reshape(()).to(dtype=out_dtype)
        input_dicts["status"] = status.detach().reshape(()).to(dtype=torch.int64)
        input_dicts["committor"] = committor.detach().to(dtype=out_dtype)
        return input_dicts


class OPESRectangularRegion(torch.nn.Module):
    """Characteristic function for a rectangular region in mixed CV space."""

    def __init__(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        periodic_min: torch.Tensor | None = None,
        periodic_max: torch.Tensor | None = None,
    ):
        super().__init__()
        lower_t = torch.as_tensor(lower, dtype=torch.double).reshape(-1)
        upper_t = torch.as_tensor(upper, dtype=torch.double).reshape(-1)
        if lower_t.shape != upper_t.shape:
            raise ValueError("Region lower/upper shapes must match.")
        size = int(lower_t.numel())
        pmin = _as_float_tensor(periodic_min, size, 0.0)
        pmax = _as_float_tensor(periodic_max, size, 0.0)
        self.register_buffer("lower", lower_t)
        self.register_buffer("upper", upper_t)
        self.register_buffer("periodic_min", pmin)
        self.register_buffer("period", pmax - pmin)

    def forward(self, cv: torch.Tensor) -> torch.Tensor:
        lower = self.lower.to(cv)
        upper = self.upper.to(cv)
        period = self.period.to(cv)
        pmin = self.periodic_min.to(cv)
        active = period > 0.0
        safe_period = torch.where(active, period, torch.ones_like(period))
        value = torch.where(active, pmin + torch.remainder(cv - pmin, safe_period), cv)
        ordinary = torch.logical_and(value >= lower, value <= upper)
        wrapped_interval = torch.logical_or(value >= lower, value <= upper)
        crosses = torch.logical_and(active, lower > upper)
        inside = torch.where(crosses, wrapped_interval, ordinary)
        return torch.all(inside).to(dtype=cv.dtype)


class OPESBasinStatus(torch.nn.Module):
    """Return -1/source, +1/target, or 0/transition for flooding paths."""

    def __init__(self, source: OPESRectangularRegion, target: OPESRectangularRegion):
        super().__init__()
        self.source = source
        self.target = target

    def forward(self, cv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        in_source = self.source(cv)
        in_target = self.target(cv)
        status = in_target.to(torch.int64) - in_source.to(torch.int64)
        committor = torch.stack((in_source, in_target))
        return status, committor


# Explicit names for the pre-existing append-only KDE approximation.  The
# original names remain imported from pydyn.sampling.base.bias for source compatibility, but
# new work should use OPESProcedure and the independent GPU-Sampling OPES key.
from pydyn.sampling.base.bias import OPESGaussianBias as LegacyOPESGaussianBias  # noqa: E402
from pydyn.sampling.base.bias import OPESPDGaussianBias as LegacyOPESPDGaussianBias  # noqa: E402
