"""Versioned pyGAS TorchScript/AOTInductor artifact bundles.

TorchScript remains the compatibility format.  AOTInductor packages use a
small positional tensor ABI so C++ does not depend on Python dictionary or
PyTree ordering.  The external JSON manifest is also used by offline tools;
the deployment-critical subset is embedded in the AOTI package metadata.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from pydyn.sampling.base.combine import CVOnlyProcedure, MetaDProcedure, TorchPathSampling, WTMetaDProcedure
from pydyn.sampling.base.opes import OPESProcedure, OPES_STATE_VERSION


MANIFEST_SCHEMA = "pygas-artifact-v1"
ABI_VERSION = 1
SUPPORTED_ROUTES = ("bias", "cvonly", "monitor", "opes")

BIAS_INPUTS = (
    "positions",
    "cell",
    "side_array",
    "cv_traj",
    "bias_traj",
    "saved_cv_nums",
)
BIAS_OUTPUTS = ("cv_now", "bias", "forces", "virial")
MONITOR_INPUTS = ("positions", "cell", "side_array")
MONITOR_OUTPUTS = ("status", "commitor")
OPES_STATE_NAMES = (
    "opes_kernel_centers",
    "opes_kernel_sigmas",
    "opes_kernel_heights",
    "opes_state_scalars",
    "opes_sigma0",
    "opes_av_cv",
    "opes_av_m2",
    "opes_state_metadata",
)
OPES_INPUTS = ("positions", "cell", "side_array", "opes_step", *OPES_STATE_NAMES)
OPES_OUTPUTS = (
    *OPES_STATE_NAMES,
    "cv_now",
    "bias",
    "forces",
    "virial",
    "opes_probability",
    "opes_rct",
    "opes_zed",
    "opes_neff",
    "opes_nker",
    "opes_work",
    "opes_deposited",
    "opes_merge_count",
    "opes_last_height",
    "opes_last_sigma",
    "opes_logweight",
    "opes_extra_bias",
    "opes_excluded",
    "status",
    "committor",
)


def route_names(route: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    route = str(route).lower()
    if route in ("bias", "cvonly"):
        return BIAS_INPUTS, BIAS_OUTPUTS
    if route == "monitor":
        return MONITOR_INPUTS, MONITOR_OUTPUTS
    if route == "opes":
        return OPES_INPUTS, OPES_OUTPUTS
    raise ValueError(f"unsupported pyGAS route: {route!r}")


def representative_inputs_from_atoms(
    model: torch.nn.Module,
    atoms: Any,
    *,
    route: str,
    neighbor_rc: float,
    history_capacity: int = 2,
    opes_capacity: int = 4096,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.double,
) -> dict[str, torch.Tensor]:
    """Build one real cutoff-neighbor input set for artifact export."""
    import numpy as np
    from ase.neighborlist import neighbor_list

    route = str(route).lower()
    if route not in SUPPORTED_ROUTES:
        raise ValueError(f"unsupported pyGAS route: {route!r}")
    target = torch.device(device)
    i, j = neighbor_list("ij", atoms, float(neighbor_rc), self_interaction=False)
    result = {
        "positions": torch.as_tensor(atoms.positions, device=target, dtype=dtype),
        "cell": torch.as_tensor(atoms.cell.array, device=target, dtype=dtype),
        "side_array": torch.as_tensor(
            np.column_stack((i, j)), device=target, dtype=torch.int64
        ).reshape(-1, 2),
    }
    if route in ("bias", "cvonly"):
        capacity = max(2, int(history_capacity))
        cv_size = int(getattr(model, "cv_dim", getattr(model, "cv_size", 1)))
        result.update(
            {
                "cv_traj": torch.zeros((capacity, cv_size), device=target, dtype=dtype),
                "bias_traj": torch.zeros((capacity,), device=target, dtype=dtype),
                "saved_cv_nums": torch.zeros((), device=target, dtype=torch.int32),
            }
        )
    elif route == "opes":
        result.update(
            {
                name: value.to(device=target, dtype=dtype)
                for name, value in model.initialize_state(int(opes_capacity)).items()
            }
        )
        result["opes_step"] = torch.zeros((), device=target, dtype=torch.int64)
    return result


class _BiasExportBase(torch.nn.Module):
    """Functional gradient wrapper shared by the MetaD export adapters."""

    def __init__(self, model: MetaDProcedure):
        super().__init__()
        self.model = model

    def _prepare(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.model.use_cv_internal_dtype:
            dtype = self.model.cv_internal_dtype
            return (
                positions.to(dtype=dtype),
                cell.to(dtype=dtype),
                cv_traj.to(dtype=dtype),
                bias_traj.to(dtype=dtype),
            )
        return positions, cell, cv_traj, bias_traj

    @staticmethod
    def _history_prefix(
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = saved_cv_nums.item()
        torch._check(count >= 0, "saved_cv_nums must be non-negative")
        torch._check(count <= cv_traj.shape[0], "saved_cv_nums exceeds cv_traj capacity")
        torch._check(count <= bias_traj.shape[0], "saved_cv_nums exceeds bias_traj capacity")
        return cv_traj[:count, :], bias_traj[:count]

    def _finish(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        gradients: tuple[torch.Tensor, torch.Tensor],
        value_and_aux: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        grad_positions, grad_cell = gradients
        bias, now_cv = value_and_aux
        out_dtype = positions.dtype
        virial = (cell.T @ (-grad_cell)).flatten()[self.model.reschedule_idx]
        return (
            now_cv.reshape(-1).to(dtype=out_dtype),
            bias.reshape(()).to(dtype=out_dtype),
            (-grad_positions).to(dtype=out_dtype),
            virial.to(dtype=out_dtype),
        )


class _MetaDEnergyCore(torch.nn.Module):
    """Scalar bias plus detached CV for AOTAutograd joint-graph capture.

    AOTI receives history tensors that have already been narrowed to the active
    prefix by the runner.  ``saved_cv_nums`` remains in the ABI so the runner
    can validate the declared capacity without putting a data-dependent slice
    in the exported graph.
    """

    def __init__(self, model: MetaDProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del bias_traj, saved_cv_nums
        if self.model.use_cv_internal_dtype:
            positions = positions.to(dtype=self.model.cv_internal_dtype)
            cell = cell.to(dtype=self.model.cv_internal_dtype)
            cv_traj = cv_traj.to(dtype=self.model.cv_internal_dtype)
        bias, now_cv = self.model._cal_bias(
            positions, cell, side_array.to(torch.int64), cv_traj
        )
        return self.model._clamp_metad_bias(bias), now_cv.reshape(-1).detach()


class _WTMetaDEnergyCore(torch.nn.Module):
    def __init__(self, model: WTMetaDProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del saved_cv_nums
        if self.model.use_cv_internal_dtype:
            positions = positions.to(dtype=self.model.cv_internal_dtype)
            cell = cell.to(dtype=self.model.cv_internal_dtype)
            cv_traj = cv_traj.to(dtype=self.model.cv_internal_dtype)
            bias_traj = bias_traj.to(dtype=self.model.cv_internal_dtype)
        bias, now_cv = self.model._cal_bias(
            positions,
            cell,
            side_array.to(torch.int64),
            cv_traj,
            bias_traj,
        )
        return self.model._clamp_metad_bias(bias), now_cv.reshape(-1).detach()


class _BiasJointFinalizer(torch.nn.Module):
    """Bind lifted state and expose the stable pyGAS bias tensor ABI."""

    def __init__(
        self,
        joint: torch.fx.GraphModule,
        lifted_state: Sequence[torch.Tensor],
        reschedule_idx: torch.Tensor,
        position_connected: bool,
        cell_connected: bool,
    ):
        super().__init__()
        self.joint = joint
        self._lifted_names: list[str] = []
        for index, value in enumerate(lifted_state):
            name = f"lifted_{index}"
            self.register_buffer(name, value.detach().clone())
            self._lifted_names.append(name)
        self.register_buffer("reschedule_idx", reschedule_idx.detach().clone())
        self.position_connected = bool(position_connected)
        self.cell_connected = bool(cell_connected)

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lifted = [getattr(self, name) for name in self._lifted_names]
        raw = self.joint(
            *lifted,
            positions,
            cell,
            side_array,
            cv_traj,
            bias_traj,
            saved_cv_nums,
        )
        bias, now_cv = raw[0], raw[1]
        gradient_index = 2
        if self.position_connected:
            grad_positions = raw[gradient_index]
            gradient_index += 1
        else:
            grad_positions = torch.zeros_like(positions)
        if self.cell_connected:
            grad_cell = raw[gradient_index]
        else:
            grad_cell = torch.zeros_like(cell)
        out_dtype = positions.dtype
        virial = (cell.T @ (-grad_cell)).flatten()[self.reschedule_idx]
        return (
            now_cv.to(dtype=out_dtype),
            bias.reshape(()).to(dtype=out_dtype),
            (-grad_positions).to(dtype=out_dtype),
            virial.to(dtype=out_dtype),
        )


class _BiasNoGradFinalizer(torch.nn.Module):
    """Bias adapter for objectives disconnected from both structure inputs."""

    def __init__(self, core: torch.nn.Module, reschedule_idx: torch.Tensor):
        super().__init__()
        self.core = core
        self.register_buffer("reschedule_idx", reschedule_idx.detach().clone())

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bias, now_cv = self.core(
            positions,
            cell,
            side_array,
            cv_traj,
            bias_traj,
            saved_cv_nums,
        )
        return (
            now_cv.to(dtype=positions.dtype),
            bias.reshape(()).to(dtype=positions.dtype),
            torch.zeros_like(positions),
            torch.zeros((9,), dtype=positions.dtype, device=positions.device),
        )


class MetaDExportAdapter(_BiasExportBase):
    def _objective(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bias, now_cv = self.model._cal_bias(positions, cell, side_array, cv_traj)
        return self.model._clamp_metad_bias(bias), now_cv

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cv_traj, bias_traj = self._history_prefix(cv_traj, bias_traj, saved_cv_nums)
        calc_pos, calc_cell, calc_cv, _ = self._prepare(positions, cell, cv_traj, bias_traj)
        gradients, value_and_aux = torch.func.grad_and_value(
            self._objective, argnums=(0, 1), has_aux=True
        )(calc_pos, calc_cell, side_array.to(torch.int64), calc_cv)
        return self._finish(positions, cell, gradients, value_and_aux)


class WTMetaDExportAdapter(_BiasExportBase):
    def _objective(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bias, now_cv = self.model._cal_bias(
            positions, cell, side_array, cv_traj, bias_traj
        )
        return self.model._clamp_metad_bias(bias), now_cv

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cv_traj, bias_traj = self._history_prefix(cv_traj, bias_traj, saved_cv_nums)
        calc_pos, calc_cell, calc_cv, calc_bias = self._prepare(
            positions, cell, cv_traj, bias_traj
        )
        gradients, value_and_aux = torch.func.grad_and_value(
            self._objective, argnums=(0, 1), has_aux=True
        )(calc_pos, calc_cell, side_array.to(torch.int64), calc_cv, calc_bias)
        return self._finish(positions, cell, gradients, value_and_aux)


class CVOnlyExportAdapter(torch.nn.Module):
    def __init__(self, model: CVOnlyProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        cv_traj: torch.Tensor,
        bias_traj: torch.Tensor,
        saved_cv_nums: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del cv_traj, bias_traj, saved_cv_nums
        out_dtype = positions.dtype
        if self.model.use_cv_internal_dtype:
            pos = positions.to(dtype=self.model.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.model.cv_internal_dtype)
        else:
            pos, calc_cell = positions, cell
        now_cv = self.model._cal_cv(pos, calc_cell, side_array.to(torch.int64))
        if now_cv.ndim == 0:
            now_cv = now_cv.unsqueeze(0)
        return (
            now_cv.to(dtype=out_dtype),
            torch.zeros((), dtype=out_dtype, device=positions.device),
            torch.zeros_like(positions),
            torch.zeros((9,), dtype=out_dtype, device=positions.device),
        )


class MonitorExportAdapter(torch.nn.Module):
    def __init__(self, model: TorchPathSampling):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        status, commitor = self.model._cal_commitor(
            positions, cell, side_array.to(torch.int64)
        )
        return status.reshape(()).to(torch.int64), commitor.reshape(-1).to(positions.dtype)


class OPESExportAdapter(torch.nn.Module):
    """Positional adapter; OPESProcedure itself supplies the tensorized state logic."""

    def __init__(self, model: OPESProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        opes_kernel_centers: torch.Tensor,
        opes_kernel_sigmas: torch.Tensor,
        opes_kernel_heights: torch.Tensor,
        opes_state_scalars: torch.Tensor,
        opes_sigma0: torch.Tensor,
        opes_av_cv: torch.Tensor,
        opes_av_m2: torch.Tensor,
        opes_state_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        outputs = self.model(
            {
                "positions": positions,
                "cell": cell,
                "side_array": side_array,
                "opes_step": opes_step,
                "opes_kernel_centers": opes_kernel_centers,
                "opes_kernel_sigmas": opes_kernel_sigmas,
                "opes_kernel_heights": opes_kernel_heights,
                "opes_state_scalars": opes_state_scalars,
                "opes_sigma0": opes_sigma0,
                "opes_av_cv": opes_av_cv,
                "opes_av_m2": opes_av_m2,
                "opes_state_metadata": opes_state_metadata,
            }
        )
        return tuple(outputs[name] for name in OPES_OUTPUTS)


class _OPESEnergyCore(torch.nn.Module):
    """Tensor-only OPES transition whose first result is the bias objective."""

    def __init__(self, model: OPESProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        opes_kernel_centers: torch.Tensor,
        opes_kernel_sigmas: torch.Tensor,
        opes_kernel_heights: torch.Tensor,
        opes_state_scalars: torch.Tensor,
        opes_sigma0: torch.Tensor,
        opes_av_cv: torch.Tensor,
        opes_av_m2: torch.Tensor,
        opes_state_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self.model.export_forward_values(
            positions,
            cell,
            side_array.to(torch.int64),
            opes_step,
            opes_kernel_centers,
            opes_kernel_sigmas,
            opes_kernel_heights,
            opes_state_scalars,
            opes_sigma0,
            opes_av_cv,
            opes_av_m2,
            opes_state_metadata,
        )


class _OPESBiasCore(torch.nn.Module):
    """The differentiable OPES bias only; state evolution is captured separately."""

    def __init__(self, model: OPESProcedure):
        super().__init__()
        self.model = model

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        opes_kernel_centers: torch.Tensor,
        opes_kernel_sigmas: torch.Tensor,
        opes_kernel_heights: torch.Tensor,
        opes_state_scalars: torch.Tensor,
        opes_sigma0: torch.Tensor,
        opes_av_cv: torch.Tensor,
        opes_av_m2: torch.Tensor,
        opes_state_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        del opes_step, opes_sigma0, opes_av_cv, opes_av_m2, opes_state_metadata
        cv = self.model._cal_cv(
            positions, cell, side_array.to(torch.int64)
        ).reshape(-1)
        probability = self.model._kernel_sum_tensor(
            cv,
            opes_kernel_centers,
            opes_kernel_sigmas,
            opes_kernel_heights,
            opes_state_scalars[0],
            opes_state_scalars[5],
        )
        bias = self.model.kbt * self.model.bias_prefactor * torch.log(
            probability / opes_state_scalars[4] + self.model.epsilon
        )
        return (bias,)


class _OPESJointFinalizer(torch.nn.Module):
    """Bind lifted OPES state and expose the stable state/force tensor ABI."""

    def __init__(
        self,
        joint: torch.fx.GraphModule,
        state_core: _OPESEnergyCore,
        lifted_state: Sequence[torch.Tensor],
        reschedule_idx: torch.Tensor,
        position_connected: bool,
        cell_connected: bool,
    ):
        super().__init__()
        self.joint = joint
        self.state_core = state_core
        self._lifted_names: list[str] = []
        for index, value in enumerate(lifted_state):
            name = f"lifted_{index}"
            self.register_buffer(name, value.detach().clone())
            self._lifted_names.append(name)
        self.register_buffer("reschedule_idx", reschedule_idx.detach().clone())
        self.position_connected = bool(position_connected)
        self.cell_connected = bool(cell_connected)

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        opes_kernel_centers: torch.Tensor,
        opes_kernel_sigmas: torch.Tensor,
        opes_kernel_heights: torch.Tensor,
        opes_state_scalars: torch.Tensor,
        opes_sigma0: torch.Tensor,
        opes_av_cv: torch.Tensor,
        opes_av_m2: torch.Tensor,
        opes_state_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        lifted = [getattr(self, name) for name in self._lifted_names]
        state_raw = self.state_core(
            positions,
            cell,
            side_array,
            opes_step,
            opes_kernel_centers,
            opes_kernel_sigmas,
            opes_kernel_heights,
            opes_state_scalars,
            opes_sigma0,
            opes_av_cv,
            opes_av_m2,
            opes_state_metadata,
        )
        gradient_raw = self.joint(
            *lifted,
            positions,
            cell,
            side_array,
            opes_step,
            opes_kernel_centers,
            opes_kernel_sigmas,
            opes_kernel_heights,
            opes_state_scalars,
            opes_sigma0,
            opes_av_cv,
            opes_av_m2,
            opes_state_metadata,
        )
        gradient_index = 1
        if self.position_connected:
            grad_positions = gradient_raw[gradient_index]
            gradient_index += 1
        else:
            grad_positions = torch.zeros_like(positions)
        if self.cell_connected:
            grad_cell = gradient_raw[gradient_index]
        else:
            grad_cell = torch.zeros_like(cell)
        virial = (cell.T @ (-grad_cell)).flatten()[self.reschedule_idx]
        # raw is bias, eight state tensors, CV, then fifteen diagnostics.
        return (
            *state_raw[1:9],
            state_raw[9].to(dtype=positions.dtype),
            state_raw[0].reshape(()).to(dtype=positions.dtype),
            (-grad_positions).to(dtype=positions.dtype),
            virial.to(dtype=positions.dtype),
            *state_raw[10:25],
        )


class _OPESNoGradFinalizer(torch.nn.Module):
    def __init__(self, core: _OPESEnergyCore, reschedule_idx: torch.Tensor):
        super().__init__()
        self.core = core
        self.register_buffer("reschedule_idx", reschedule_idx.detach().clone())

    def forward(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        opes_step: torch.Tensor,
        opes_kernel_centers: torch.Tensor,
        opes_kernel_sigmas: torch.Tensor,
        opes_kernel_heights: torch.Tensor,
        opes_state_scalars: torch.Tensor,
        opes_sigma0: torch.Tensor,
        opes_av_cv: torch.Tensor,
        opes_av_m2: torch.Tensor,
        opes_state_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        raw = self.core(
            positions,
            cell,
            side_array,
            opes_step,
            opes_kernel_centers,
            opes_kernel_sigmas,
            opes_kernel_heights,
            opes_state_scalars,
            opes_sigma0,
            opes_av_cv,
            opes_av_m2,
            opes_state_metadata,
        )
        return (
            *raw[1:9],
            raw[9].to(dtype=positions.dtype),
            raw[0].reshape(()).to(dtype=positions.dtype),
            torch.zeros_like(positions),
            torch.zeros((9,), dtype=positions.dtype, device=positions.device),
            *raw[10:25],
        )


def make_export_adapter(model: torch.nn.Module, route: str) -> torch.nn.Module:
    route = str(route).lower()
    if route == "bias":
        if isinstance(model, WTMetaDProcedure):
            return WTMetaDExportAdapter(model)
        if isinstance(model, MetaDProcedure):
            return MetaDExportAdapter(model)
        raise TypeError("bias export needs MetaDProcedure or WTMetaDProcedure")
    if route == "cvonly" and isinstance(model, CVOnlyProcedure):
        return CVOnlyExportAdapter(model)
    if route == "monitor" and isinstance(model, TorchPathSampling):
        return MonitorExportAdapter(model)
    if route == "opes" and isinstance(model, OPESProcedure):
        return OPESExportAdapter(model)
    raise TypeError(f"model {type(model).__name__} is not compatible with route {route!r}")


def _active_history_inputs(
    example_inputs: Mapping[str, torch.Tensor], max_cv_nums: int
) -> dict[str, torch.Tensor]:
    """Return an AOTI call mapping with history narrowed to its active prefix."""
    result = dict(example_inputs)
    count = int(result["saved_cv_nums"].item())
    if count < 0 or count > int(max_cv_nums):
        raise ValueError(
            f"saved_cv_nums={count} is outside the declared range 0..{max_cv_nums}"
        )
    if count > int(result["cv_traj"].shape[0]):
        raise ValueError("saved_cv_nums exceeds cv_traj capacity")
    if count > int(result["bias_traj"].reshape(-1).shape[0]):
        raise ValueError("saved_cv_nums exceeds bias_traj capacity")
    result["cv_traj"] = result["cv_traj"][:count, :]
    result["bias_traj"] = result["bias_traj"].reshape(-1)[:count]
    return result


def _capture_bias_joint(
    model: MetaDProcedure,
    ordered_inputs: tuple[torch.Tensor, ...],
) -> torch.nn.Module:
    """Capture an explicit bias/force/cell-gradient graph for AOTI.

    ``torch.func.grad`` nested directly in ``torch.export`` still reaches a
    FakeTensor storage access in PyTorch 2.13 for common norm/clamp CV graphs.
    AOTAutograd's export API produces the same functional gradient as an
    explicit ATen joint graph, which can then be safely exported and packaged.
    """
    from torch._dynamo.source import ConstantSource
    from torch._functorch.aot_autograd import aot_export_module
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        ShapeEnv,
        StatelessSymbolicContext,
    )

    core: torch.nn.Module
    if isinstance(model, WTMetaDProcedure):
        core = _WTMetaDEnergyCore(model)
    else:
        core = _MetaDEnergyCore(model)
    for parameter in core.parameters():
        parameter.requires_grad_(False)

    real_inputs = list(ordered_inputs)
    grad_inputs = list(real_inputs)
    probe_pos = real_inputs[0].detach().requires_grad_(True)
    probe_cell = real_inputs[1].detach().requires_grad_(True)
    probe_inputs = list(real_inputs)
    probe_inputs[0] = probe_pos
    probe_inputs[1] = probe_cell
    with torch.enable_grad():
        probe_loss, _ = core(*probe_inputs)
        if probe_loss.requires_grad:
            probe_gradients = torch.autograd.grad(
                probe_loss,
                (probe_pos, probe_cell),
                allow_unused=True,
                materialize_grads=False,
            )
        else:
            probe_gradients = (None, None)
    position_connected = probe_gradients[0] is not None
    cell_connected = probe_gradients[1] is not None
    if not position_connected and not cell_connected:
        return _BiasNoGradFinalizer(core, model.reschedule_idx)
    grad_inputs[0] = real_inputs[0].detach().requires_grad_(position_connected)
    grad_inputs[1] = real_inputs[1].detach().requires_grad_(cell_connected)

    fake_mode = FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True)
    fake_inputs: list[torch.Tensor] = []
    for index, value in enumerate(grad_inputs):
        if index == 2:
            context = StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
            )
            fake_inputs.append(
                fake_mode.from_tensor(
                    value,
                    source=ConstantSource("side_array"),
                    symbolic_context=context,
                )
            )
        elif index == 3:
            context = StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
            )
            fake_inputs.append(
                fake_mode.from_tensor(
                    value,
                    source=ConstantSource("cv_history"),
                    symbolic_context=context,
                )
            )
        elif index == 4:
            history_size = fake_inputs[3].shape[0]
            with fake_mode:
                fake_inputs.append(
                    torch.empty(
                        (history_size,),
                        dtype=value.dtype,
                        device=value.device,
                    )
                )
        else:
            fake_inputs.append(fake_mode.from_tensor(value, static_shapes=True))

    with fake_mode:
        joint, signature = aot_export_module(
            core,
            tuple(fake_inputs),
            trace_joint=True,
            output_loss_index=0,
            dynamic_shapes=True,
        )
    backward = signature.backward_signature
    if backward is None:
        raise RuntimeError("AOTAutograd did not produce a backward signature")
    expected_grad_inputs: set[str] = set()
    if position_connected:
        expected_grad_inputs.add(signature.user_inputs[0])
    if cell_connected:
        expected_grad_inputs.add(signature.user_inputs[1])
    actual_grad_inputs = set(backward.gradients_to_user_inputs.values())
    if actual_grad_inputs != expected_grad_inputs:
        raise RuntimeError(
            "bias export must produce gradients for exactly positions and cell; "
            f"got {sorted(actual_grad_inputs)}"
        )
    if backward.gradients_to_parameters:
        raise RuntimeError("bias export unexpectedly produced parameter gradients")

    parameters = dict(core.named_parameters(remove_duplicate=False))
    buffers = dict(core.named_buffers(remove_duplicate=False))
    lifted_state = [parameters[name] for name in signature.parameters]
    lifted_state.extend(buffers[name] for name in signature.buffers)
    return _BiasJointFinalizer(
        joint,
        lifted_state,
        model.reschedule_idx,
        position_connected,
        cell_connected,
    )


def _capture_opes_joint(
    model: OPESProcedure,
    ordered_inputs: tuple[torch.Tensor, ...],
) -> torch.nn.Module:
    """Capture one functional OPES transition plus force and cell gradient."""
    from torch._dynamo.source import ConstantSource
    from torch._functorch.aot_autograd import aot_export_module
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        ShapeEnv,
        StatelessSymbolicContext,
    )

    state_core = _OPESEnergyCore(model)
    core = _OPESBiasCore(copy.deepcopy(model))
    for parameter in core.parameters():
        parameter.requires_grad_(False)

    real_inputs = list(ordered_inputs)
    probe_pos = real_inputs[0].detach().requires_grad_(True)
    probe_cell = real_inputs[1].detach().requires_grad_(True)
    probe_inputs = list(real_inputs)
    probe_inputs[0] = probe_pos
    probe_inputs[1] = probe_cell
    with torch.enable_grad():
        probe_outputs = core(*probe_inputs)
        probe_loss = probe_outputs[0]
        if probe_loss.requires_grad:
            probe_gradients = torch.autograd.grad(
                probe_loss,
                (probe_pos, probe_cell),
                allow_unused=True,
                materialize_grads=False,
            )
        else:
            probe_gradients = (None, None)
    position_connected = probe_gradients[0] is not None
    cell_connected = probe_gradients[1] is not None
    if not position_connected and not cell_connected:
        return _OPESNoGradFinalizer(state_core, model.reschedule_idx)

    grad_inputs = list(real_inputs)
    grad_inputs[0] = real_inputs[0].detach().requires_grad_(position_connected)
    grad_inputs[1] = real_inputs[1].detach().requires_grad_(cell_connected)
    fake_mode = FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True)
    fake_inputs: list[torch.Tensor] = []
    for index, value in enumerate(grad_inputs):
        if index == 2:
            context = StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
            )
            fake_inputs.append(
                fake_mode.from_tensor(
                    value,
                    source=ConstantSource("side_array"),
                    symbolic_context=context,
                )
            )
        else:
            fake_inputs.append(fake_mode.from_tensor(value, static_shapes=True))

    with fake_mode:
        joint, signature = aot_export_module(
            core,
            tuple(fake_inputs),
            trace_joint=True,
            output_loss_index=0,
            dynamic_shapes=True,
        )
    backward = signature.backward_signature
    if backward is None:
        raise RuntimeError("AOTAutograd did not produce an OPES backward signature")
    expected_grad_inputs: set[str] = set()
    if position_connected:
        expected_grad_inputs.add(signature.user_inputs[0])
    if cell_connected:
        expected_grad_inputs.add(signature.user_inputs[1])
    actual_grad_inputs = set(backward.gradients_to_user_inputs.values())
    if actual_grad_inputs != expected_grad_inputs:
        raise RuntimeError(
            "OPES export must produce gradients for exactly positions and cell; "
            f"got {sorted(actual_grad_inputs)}"
        )
    if backward.gradients_to_parameters:
        raise RuntimeError("OPES export unexpectedly produced parameter gradients")

    parameters = dict(core.named_parameters(remove_duplicate=False))
    buffers = dict(core.named_buffers(remove_duplicate=False))
    lifted_state = [parameters[name] for name in signature.parameters]
    lifted_state.extend(buffers[name] for name in signature.buffers)
    return _OPESJointFinalizer(
        joint,
        state_core,
        lifted_state,
        model.reschedule_idx,
        position_connected,
        cell_connected,
    )


def audit_unregistered_tensors(model: torch.nn.Module) -> list[str]:
    """Return direct Tensor attributes that are not parameters or buffers."""
    problems: list[str] = []
    for module_name, module in model.named_modules():
        registered = set(module._parameters) | set(module._buffers)
        for name, value in vars(module).items():
            if name.startswith("_") or name in registered:
                continue
            if isinstance(value, torch.Tensor):
                prefix = f"{module_name}." if module_name else ""
                problems.append(prefix + name)
    return problems


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _tensor_spec(
    name: str,
    tensor: torch.Tensor,
    max_edges: int | None,
    max_cv_nums: int | None = None,
) -> dict[str, Any]:
    shape: list[int | str] = list(tensor.shape)
    dynamic: dict[str, dict[str, int]] = {}
    if name == "side_array" and max_edges is not None:
        shape[0] = "n_edges"
        dynamic["0"] = {"min": 0, "max": int(max_edges)}
    if name in ("cv_traj", "bias_traj") and max_cv_nums is not None:
        shape[0] = "saved_cv_nums"
        dynamic["0"] = {"min": 0, "max": int(max_cv_nums)}
    return {
        "name": name,
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "shape": shape,
        "dynamic_dims": dynamic,
        "stride": list(tensor.stride()),
        "device": tensor.device.type,
    }


def extract_scientific_metadata(model: torch.nn.Module, route: str) -> dict[str, Any]:
    result: dict[str, Any] = {"model_name": model.__class__.__qualname__}
    cv_size = getattr(model, "cv_size", getattr(model, "cv_dim", None))
    if cv_size is not None:
        result["cv_size"] = int(cv_size)
        result["cv_components"] = [
            {
                "index": index,
                "name": f"cv_{index}",
                "unit": "model_native_unspecified",
                "level": "model_defined",
                "periodic": False,
                "period_min": None,
                "period_max": None,
                "reducer": "model_defined",
            }
            for index in range(int(cv_size))
        ]
    wt_biases: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not all(hasattr(module, key) for key in ("sigma", "weight", "scale")):
            continue
        temperature = None
        for key in ("temper", "temp", "temperature", "T"):
            if hasattr(module, key):
                temperature = getattr(module, key)
                break
        bias_factor = None
        for key in ("bias_factor", "gamma"):
            if hasattr(module, key):
                bias_factor = getattr(module, key)
                break
        if temperature is None or bias_factor is None:
            continue
        item = {
            "name": name,
            "sigma": _jsonable(getattr(module, "sigma")),
            "weight": _jsonable(getattr(module, "weight")),
            "scale": _jsonable(getattr(module, "scale")),
            "temperature": float(temperature),
            "bias_factor": float(bias_factor),
        }
        if hasattr(module, "pdl"):
            item["cv_wrap"] = _jsonable(getattr(module, "pdl"))
        wt_biases.append(item)
    if wt_biases:
        result["wtmetad_biases"] = wt_biases
        if len(wt_biases) == 1:
            result["default_wtmetad_bias"] = wt_biases[0]["name"]
    if route == "opes" and hasattr(model, "opes_metadata"):
        periodic_max = model.periodic_min + model.period
        result["opes"] = {
            "mode": "EXPLORE" if model.explore else "METAD",
            "kbt": model.kbt,
            "barrier": model.barrier,
            "bias_factor": model.biasfactor,
            "bias_prefactor": model.bias_prefactor,
            "pace": model.pace,
            "epsilon": model.epsilon,
            "kernel_cutoff": math.sqrt(model.cutoff2),
            "compression_threshold": math.sqrt(model.threshold2),
            "sigma": _jsonable(model.sigma0_init),
            "sigma_min": _jsonable(model.sigma_min),
            "adaptive_sigma": model.adaptive_sigma,
            "adaptive_sigma_stride": model.adaptive_sigma_stride,
            "fixed_sigma": model.fixed_sigma,
            "recursive_merge": model.recursive_merge,
            "no_zed": model.no_zed,
            "calc_work": model.calc_work,
            "periodic_min": _jsonable(model.periodic_min),
            "periodic_max": _jsonable(periodic_max),
        }
        components = result.get("cv_components", [])
        for index, component in enumerate(components):
            period = float(model.period[index].detach().cpu())
            if period > 0.0:
                component["periodic"] = True
                component["period_min"] = float(
                    model.periodic_min[index].detach().cpu()
                )
                component["period_max"] = float(periodic_max[index].detach().cpu())
        result["opes_metadata"] = _jsonable(getattr(model, "opes_metadata"))
        result["opes_state_version"] = OPES_STATE_VERSION
        initial = model.initialize_state(1)
        result["opes_initial_state"] = {
            name: _jsonable(initial[name])
            for name in (
                "opes_state_scalars",
                "opes_sigma0",
                "opes_av_cv",
                "opes_av_m2",
                "opes_state_metadata",
            )
        }
    if route == "monitor":
        result["monitor"] = {
            "status_vocabulary": "model_defined",
            "boundary_semantics": "model_defined",
        }
    return result


def initial_opes_state_from_manifest(
    manifest: Mapping[str, Any],
    capacity: int,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    if manifest.get("route") != "opes":
        raise ValueError("Only an OPES manifest can initialize OPES state")
    declared = int(manifest.get("opes_kernel_capacity") or 0)
    if capacity <= 0 or (declared and capacity > declared):
        raise ValueError(f"OPES capacity must be in 1..{declared}")
    cv_size = int(manifest["cv_size"])
    initial = manifest.get("scientific", {}).get("opes_initial_state")
    if not isinstance(initial, Mapping):
        raise ValueError("OPES manifest does not contain initial state metadata")
    target = torch.device(device)
    state = {
        "opes_kernel_centers": torch.zeros((capacity, cv_size), device=target, dtype=dtype),
        "opes_kernel_sigmas": torch.zeros((capacity, cv_size), device=target, dtype=dtype),
        "opes_kernel_heights": torch.zeros((capacity,), device=target, dtype=dtype),
    }
    for name in (
        "opes_state_scalars",
        "opes_sigma0",
        "opes_av_cv",
        "opes_av_m2",
        "opes_state_metadata",
    ):
        state[name] = torch.as_tensor(initial[name], device=target, dtype=dtype)
    return state


def _bundle_paths(output_stem: str | Path) -> dict[str, Path]:
    path = Path(output_stem)
    text = str(path)
    if text.endswith(".manifest.json"):
        text = text[: -len(".manifest.json")]
    elif path.suffix in (".pt", ".pt2"):
        text = text[: -len(path.suffix)]
    stem = Path(text)
    return {
        "torchscript": Path(str(stem) + ".pt"),
        "aoti": Path(str(stem) + ".pt2"),
        "manifest": Path(str(stem) + ".manifest.json"),
    }


def manifest_path_for(artifact: str | Path) -> Path:
    return _bundle_paths(artifact)["manifest"]


def load_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    manifest_path = source if source.name.endswith(".manifest.json") else manifest_path_for(source)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"pyGAS manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported pyGAS manifest: {manifest_path}")
    if int(payload.get("abi_version", -1)) != ABI_VERSION:
        raise ValueError(f"unsupported pyGAS ABI version in {manifest_path}")
    payload["_manifest_path"] = str(manifest_path.resolve())
    return payload


def _artifact_from_manifest(manifest: Mapping[str, Any], kind: str) -> Path:
    manifest_path = Path(str(manifest["_manifest_path"]))
    entry = manifest.get("artifacts", {}).get(kind)
    if not isinstance(entry, Mapping) or not entry.get("path"):
        raise ValueError(f"manifest has no {kind} artifact")
    path = Path(str(entry["path"]))
    return path if path.is_absolute() else manifest_path.parent / path


@dataclass(frozen=True)
class ArtifactBundle:
    torchscript: Path | None
    aoti: Path | None
    manifest: Path


class ArtifactRunner:
    """Load and execute either legacy TorchScript or a manifest-backed AOTI package."""

    def __init__(self, artifact: str | Path, device: str | torch.device = "cpu"):
        requested = Path(artifact)
        self.device = torch.device(device)
        self.manifest: dict[str, Any] | None = None
        if requested.name.endswith(".manifest.json"):
            self.manifest = load_manifest(requested)
            preferred = str(self.manifest.get("deployment_backend", "aoti"))
            requested = _artifact_from_manifest(self.manifest, preferred)
        self.path = requested
        if requested.suffix == ".pt2":
            if self.manifest is None:
                self.manifest = load_manifest(requested)
            declared = _artifact_from_manifest(self.manifest, "aoti").resolve()
            if declared != requested.resolve():
                raise RuntimeError(
                    f"AOTI manifest points to {declared}, not requested package {requested.resolve()}"
                )
            entry = self.manifest["artifacts"]["aoti"]
            expected_hash = str(entry.get("sha256", ""))
            actual_hash = _sha256(requested)
            if not expected_hash or actual_hash != expected_hash:
                raise RuntimeError(
                    f"AOTI artifact SHA-256 mismatch for {requested}: "
                    f"manifest={expected_hash or '<missing>'}, actual={actual_hash}"
                )
            expected = str(self.manifest["toolchain"]["torch_version"])
            if torch.__version__ != expected:
                raise RuntimeError(
                    f"AOTI package needs torch {expected}, current runtime is {torch.__version__}"
                )
            if self.device.type != "cuda" or not torch.cuda.is_available():
                raise RuntimeError("GPU-Sampling AOTI packages require an available CUDA device")
            toolchain = self.manifest["toolchain"]
            if torch.version.cuda != toolchain.get("cuda_version"):
                raise RuntimeError(
                    "AOTI package CUDA toolkit mismatch: "
                    f"package={toolchain.get('cuda_version')}, runtime={torch.version.cuda}"
                )
            runtime_abi = (
                bool(torch.compiled_with_cxx11_abi())
                if hasattr(torch, "compiled_with_cxx11_abi")
                else None
            )
            if runtime_abi != toolchain.get("cxx11_abi"):
                raise RuntimeError(
                    "AOTI package C++ ABI mismatch: "
                    f"package={toolchain.get('cxx11_abi')}, runtime={runtime_abi}"
                )
            expected_capability = toolchain.get("compute_capability")
            actual_capability = list(torch.cuda.get_device_capability(self.device))
            if expected_capability != actual_capability:
                raise RuntimeError(
                    "AOTI package compute-capability mismatch: "
                    f"package={expected_capability}, runtime={actual_capability}"
                )
            self.backend = "aoti"
            self.input_names = tuple(self.manifest["abi"]["input_names"])
            self.output_names = tuple(self.manifest["abi"]["output_names"])
            self.model = torch._inductor.aoti_load_package(str(requested))
        elif requested.suffix == ".pt":
            self.backend = "torchscript"
            self.input_names = ()
            self.output_names = ()
            self.model = torch.jit.load(str(requested), map_location=self.device).to(self.device).eval()
            if self.manifest is None and manifest_path_for(requested).is_file():
                self.manifest = load_manifest(requested)
        else:
            raise ValueError(f"model must be .pt, .pt2, or .manifest.json: {requested}")

    @property
    def route(self) -> str | None:
        return str(self.manifest["route"]) if self.manifest else None

    @property
    def cv_size(self) -> int | None:
        if self.manifest and self.manifest.get("cv_size") is not None:
            return int(self.manifest["cv_size"])
        return None

    def __call__(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.backend == "torchscript":
            raw = self.model(dict(inputs))
            return {str(key): value for key, value in raw.items()}
        missing = [name for name in self.input_names if name not in inputs]
        if missing:
            raise KeyError(f"AOTI inputs missing: {missing}")
        call_inputs = dict(inputs)
        if self.route in ("bias", "cvonly"):
            call_inputs = _active_history_inputs(
                call_inputs, int(self.manifest["max_cv_nums"])
            )
        schema = {item["name"]: item for item in self.manifest["abi"]["inputs"]}
        for name in self.input_names:
            value = call_inputs[name]
            expected = schema[name]
            actual_dtype = str(value.dtype).replace("torch.", "")
            if actual_dtype != expected["dtype"]:
                raise TypeError(
                    f"AOTI input {name} needs dtype {expected['dtype']}, got {actual_dtype}"
                )
            if value.device.type != expected["device"]:
                raise RuntimeError(
                    f"AOTI input {name} needs device {expected['device']}, "
                    f"got {value.device.type}"
                )
            if value.ndim != len(expected["shape"]):
                raise ValueError(
                    f"AOTI input {name} needs rank {len(expected['shape'])}, got {value.ndim}"
                )
            for dim, declared in enumerate(expected["shape"]):
                if isinstance(declared, int) and value.shape[dim] != declared:
                    raise ValueError(
                        f"AOTI input {name} dimension {dim} needs {declared}, "
                        f"got {value.shape[dim]}"
                    )
            for dim_text, limits in expected.get("dynamic_dims", {}).items():
                size = int(value.shape[int(dim_text)])
                if size < int(limits["min"]) or size > int(limits["max"]):
                    raise ValueError(
                        f"AOTI input {name} dimension {dim_text}={size} is outside "
                        f"{limits['min']}..{limits['max']}"
                    )
        ordered = [call_inputs[name].contiguous() for name in self.input_names]
        raw = self.model(*ordered)
        values = list(raw) if isinstance(raw, (tuple, list)) else [raw]
        if len(values) != len(self.output_names):
            raise RuntimeError(
                f"AOTI returned {len(values)} tensors, expected {len(self.output_names)}"
            )
        return dict(zip(self.output_names, values))


def _aoti_compile_configs(
    route: str,
    embedded_metadata: Mapping[str, str],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return route-safe AOTInductor options for a packaged model."""
    configs: dict[str, Any] = {
        "aot_inductor.check_lowerbound": False,
        "aot_inductor.metadata": dict(embedded_metadata),
    }
    configs.update(dict(overrides or {}))
    if route == "opes":
        # Torch 2.13/cu129 can alias OPES scalar diagnostics to reused zero
        # buffers (for example logweight at the initial step).  These settings
        # are correctness constraints, so callers cannot override them.
        configs.update(allow_buffer_reuse=False, inplace_buffers=False)
    return configs


def export_model_bundle(
    model: torch.nn.Module,
    example_inputs: Mapping[str, torch.Tensor],
    output_stem: str | Path,
    *,
    route: str,
    formats: Iterable[str] = ("torchscript", "aoti"),
    deployment_backend: str = "aoti",
    neighbor_rc: float | None = None,
    max_neighbors: int | None = None,
    scientific_metadata: Mapping[str, Any] | None = None,
    build_source: str | Path | None = None,
    workflow: str | Path | None = None,
    structure: str | Path | None = None,
    overwrite: bool = False,
    inductor_configs: Mapping[str, Any] | None = None,
) -> ArtifactBundle:
    """Build an atomic TorchScript/AOTI artifact bundle from one eager model."""
    route = str(route).lower()
    input_names, output_names = route_names(route)
    requested_formats = tuple(dict.fromkeys(str(item).lower() for item in formats))
    if not requested_formats or set(requested_formats).difference(("torchscript", "aoti")):
        raise ValueError("formats must contain torchscript and/or aoti")
    if deployment_backend not in requested_formats:
        raise ValueError("deployment_backend must be one of the generated formats")
    missing = [name for name in input_names if name not in example_inputs]
    if missing:
        raise KeyError(f"example inputs missing: {missing}")
    paths = _bundle_paths(output_stem)
    paths["manifest"].parent.mkdir(parents=True, exist_ok=True)
    for kind in (*requested_formats, "manifest"):
        if paths[kind].exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite {paths[kind]}")

    n_atoms = int(example_inputs["positions"].shape[0])
    cv_size = getattr(model, "cv_size", getattr(model, "cv_dim", None))
    if cv_size is None:
        if route == "opes":
            cv_size = int(example_inputs["opes_sigma0"].numel())
        elif route in ("bias", "cvonly"):
            cv_size = int(example_inputs["cv_traj"].shape[1])
    max_edges = n_atoms * int(max_neighbors) if max_neighbors is not None else None
    max_cv_nums = (
        int(example_inputs["cv_traj"].shape[0]) if route in ("bias", "cvonly") else None
    )
    if "aoti" in requested_formats:
        version = torch.__version__.split("+")[0]
        if version != "2.13.0":
            raise RuntimeError(f"AOTI bundle requires torch 2.13.0, got {torch.__version__}")
        if platform.system() != "Linux":
            raise RuntimeError("AOTI deployment packages are built in Linux/WSL; use TorchScript here")
        if example_inputs["positions"].device.type != "cuda":
            raise RuntimeError("GPU-Sampling AOTI packages require CUDA example inputs")
        if max_edges is None or max_edges < 2:
            raise ValueError("AOTI export requires max_neighbors and max_edges >= 2")
        if int(example_inputs["side_array"].shape[0]) < 2:
            raise ValueError("AOTI export needs a representative example with at least two directed edges")
        unregistered = audit_unregistered_tensors(model)
        if unregistered:
            raise ValueError("unregistered Tensor attributes block sound export: " + ", ".join(unregistered))

    ordered_inputs = tuple(example_inputs[name] for name in input_names)
    adapter = make_export_adapter(copy.deepcopy(model).eval(), route)
    adapter = adapter.to(device=example_inputs["positions"].device)
    eager_outputs = adapter(*ordered_inputs)
    if not isinstance(eager_outputs, (tuple, list)):
        eager_outputs = (eager_outputs,)
    if len(eager_outputs) != len(output_names):
        raise RuntimeError(f"adapter returned {len(eager_outputs)} outputs; expected {len(output_names)}")
    if cv_size is None:
        if route in ("bias", "cvonly", "opes"):
            cv_size = int(eager_outputs[0 if route != "opes" else 8].numel())
        elif route == "monitor":
            cv_size = int(eager_outputs[1].numel())

    source_paths = {
        "build_source": Path(build_source).resolve() if build_source else None,
        "workflow": Path(workflow).resolve() if workflow else None,
        "structure": Path(structure).resolve() if structure else None,
    }
    scientific = extract_scientific_metadata(model, route)
    scientific.update(_jsonable(dict(scientific_metadata or {})))
    scientific.setdefault("model_name", model.__class__.__qualname__)
    scientific.setdefault(
        "cv_components",
        [
            {
                "index": index,
                "name": f"cv_{index}",
                "unit": "model_native_unspecified",
                "level": "model_defined",
                "periodic": False,
                "period_min": None,
                "period_max": None,
                "reducer": "model_defined",
            }
            for index in range(int(cv_size or 0))
        ],
    )
    toolchain = {
        "torch_version": torch.__version__,
        "required_libtorch_version": torch.__version__.split("+")[0],
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cxx11_abi": bool(torch.compiled_with_cxx11_abi())
        if hasattr(torch, "compiled_with_cxx11_abi")
        else None,
        "compute_capability": (
            list(torch.cuda.get_device_capability(example_inputs["positions"].device))
            if example_inputs["positions"].device.type == "cuda"
            else None
        ),
        "gpu_name": (
            torch.cuda.get_device_name(example_inputs["positions"].device)
            if example_inputs["positions"].device.type == "cuda"
            else None
        ),
    }
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "schema_version": 1,
        "abi_version": ABI_VERSION,
        "route": route,
        "artifact_backends": list(requested_formats),
        "deployment_backend": deployment_backend,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(Path(__file__).resolve().parents[1]),
        "build_command": [str(item) for item in sys.argv],
        "n_atoms": n_atoms,
        "cv_size": int(cv_size) if cv_size is not None else None,
        "neighbor_rc": neighbor_rc,
        "max_neighbors": max_neighbors,
        "max_edges": max_edges,
        "max_cv_nums": max_cv_nums,
        "opes_kernel_capacity": (
            int(example_inputs["opes_kernel_centers"].shape[0]) if route == "opes" else None
        ),
        "opes_state_version": OPES_STATE_VERSION if route == "opes" else None,
        "toolchain": toolchain,
        "abi": {
            "input_names": list(input_names),
            "output_names": list(output_names),
            "inputs": [
                _tensor_spec(name, example_inputs[name], max_edges, max_cv_nums)
                for name in input_names
            ],
            "outputs": [
                _tensor_spec(name, value, None)
                for name, value in zip(output_names, eager_outputs)
            ],
        },
        "scientific": scientific,
        "sources": {
            name: {"path": str(path) if path else None, "sha256": _sha256(path)}
            for name, path in source_paths.items()
        },
        "artifacts": {},
    }
    embedded_metadata = {
        "pygas.schema": MANIFEST_SCHEMA,
        "pygas.abi_version": str(ABI_VERSION),
        "pygas.route": route,
        "pygas.input_names": ",".join(input_names),
        "pygas.output_names": ",".join(output_names),
        "pygas.torch_version": torch.__version__,
        "pygas.cuda_version": str(torch.version.cuda or "cpu"),
        "pygas.cxx11_abi": (
            "1" if toolchain["cxx11_abi"] else "0"
            if toolchain["cxx11_abi"] is not None
            else "unknown"
        ),
        "pygas.n_atoms": str(n_atoms),
        "pygas.cv_size": str(cv_size if cv_size is not None else -1),
        "pygas.max_edges": str(max_edges if max_edges is not None else -1),
        "pygas.max_cv_nums": str(manifest["max_cv_nums"] or -1),
        "pygas.opes_kernel_capacity": str(manifest["opes_kernel_capacity"] or -1),
        "pygas.compute_capability": (
            ".".join(str(item) for item in toolchain["compute_capability"])
            if toolchain["compute_capability"]
            else "cpu"
        ),
    }
    if route == "opes":
        initial_state = scientific.get("opes_initial_state", {})
        for name, value in initial_state.items():
            embedded_metadata[f"pygas.opes.initial.{name}"] = json.dumps(
                value, separators=(",", ":")
            )
    for item in manifest["abi"]["inputs"]:
        prefix = f"pygas.input.{item['name']}"
        embedded_metadata[prefix + ".dtype"] = str(item["dtype"])
        embedded_metadata[prefix + ".shape"] = json.dumps(item["shape"], separators=(",", ":"))
        embedded_metadata[prefix + ".dynamic_dims"] = json.dumps(
            item["dynamic_dims"], separators=(",", ":")
        )
    for item in manifest["abi"]["outputs"]:
        prefix = f"pygas.output.{item['name']}"
        embedded_metadata[prefix + ".dtype"] = str(item["dtype"])
        embedded_metadata[prefix + ".shape"] = json.dumps(item["shape"], separators=(",", ":"))

    with tempfile.TemporaryDirectory(prefix="pygas-artifact-", dir=paths["manifest"].parent) as tmp:
        stage = Path(tmp)
        staged_paths = {
            "torchscript": stage / paths["torchscript"].name,
            "aoti": stage / paths["aoti"].name,
            "manifest": stage / paths["manifest"].name,
        }
        if "torchscript" in requested_formats:
            scripted_model = torch.jit.script(copy.deepcopy(model).cpu().eval())
            torch.jit.save(scripted_model, str(staged_paths["torchscript"]))
            torch.jit.load(str(staged_paths["torchscript"]), map_location="cpu")
        if "aoti" in requested_formats:
            edge_dim = torch.export.Dim("n_edges", min=0, max=int(max_edges))
            aoti_inputs = dict(example_inputs)
            trace_inputs = dict(example_inputs)
            aoti_adapter: torch.nn.Module = adapter
            history_dim = None
            if route in ("bias", "cvonly"):
                if max_cv_nums is None or max_cv_nums < 2:
                    raise ValueError(
                        f"{route} AOTI export requires a history capacity of at least two"
                    )
                aoti_inputs = _active_history_inputs(example_inputs, max_cv_nums)
                trace_count = max(2, int(aoti_inputs["cv_traj"].shape[0]))
                trace_inputs["cv_traj"] = example_inputs["cv_traj"][:trace_count, :]
                trace_inputs["bias_traj"] = example_inputs["bias_traj"].reshape(-1)[:trace_count]
                trace_ordered = tuple(trace_inputs[name] for name in input_names)
                if route == "bias":
                    aoti_adapter = _capture_bias_joint(
                        copy.deepcopy(model).eval().to(example_inputs["positions"].device),
                        trace_ordered,
                    )
                history_dim = torch.export.Dim(
                    "history_size", min=0, max=int(max_cv_nums)
                )
            elif route == "opes":
                trace_ordered = ordered_inputs
                aoti_adapter = _capture_opes_joint(
                    copy.deepcopy(model).eval().to(example_inputs["positions"].device),
                    trace_ordered,
                )
            else:
                trace_ordered = ordered_inputs
            dynamic_shapes: list[Any] = []
            for name in input_names:
                if name == "side_array":
                    dynamic_shapes.append({0: edge_dim})
                elif history_dim is not None and name in ("cv_traj", "bias_traj"):
                    dynamic_shapes.append({0: history_dim})
                else:
                    dynamic_shapes.append(None)
            configs = _aoti_compile_configs(route, embedded_metadata, inductor_configs)
            manifest["aoti_compile_options"] = {
                key: configs[key]
                for key in ("allow_buffer_reuse", "inplace_buffers")
                if key in configs
            }
            if Path("/usr/lib/wsl/lib").is_dir():
                current = os.environ.get("LIBRARY_PATH", "")
                if "/usr/lib/wsl/lib" not in current.split(":"):
                    os.environ["LIBRARY_PATH"] = "/usr/lib/wsl/lib" + (":" + current if current else "")
            exported = torch.export.export(
                aoti_adapter,
                trace_ordered,
                dynamic_shapes=tuple(dynamic_shapes),
                strict=False,
            )
            torch._inductor.aoti_compile_and_package(
                exported,
                package_path=str(staged_paths["aoti"]),
                inductor_configs=configs,
            )
            loaded = torch._inductor.aoti_load_package(str(staged_paths["aoti"]))
            runtime_ordered = tuple(aoti_inputs[name] for name in input_names)
            actual = loaded(*[value.contiguous() for value in runtime_ordered])
            actual_values = list(actual) if isinstance(actual, (tuple, list)) else [actual]
            if len(actual_values) != len(eager_outputs):
                raise RuntimeError("AOTI self-check returned the wrong number of outputs")
            for name, expected, observed in zip(output_names, eager_outputs, actual_values):
                if expected.dtype.is_floating_point:
                    torch.testing.assert_close(
                        observed,
                        expected,
                        rtol=1.0e-10,
                        atol=1.0e-10,
                        msg=lambda message: (
                            f"AOTI self-check mismatch for {name}: {message}"
                        ),
                    )
                elif not torch.equal(observed, expected):
                    raise RuntimeError(f"AOTI self-check mismatch for {name}")

        for kind in requested_formats:
            manifest["artifacts"][kind] = {
                "path": paths[kind].name,
                "sha256": _sha256(staged_paths[kind]),
                "bytes": staged_paths[kind].stat().st_size,
            }
        staged_paths["manifest"].write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for kind in requested_formats:
            os.replace(staged_paths[kind], paths[kind])
        os.replace(staged_paths["manifest"], paths["manifest"])

    return ArtifactBundle(
        torchscript=paths["torchscript"] if "torchscript" in requested_formats else None,
        aoti=paths["aoti"] if "aoti" in requested_formats else None,
        manifest=paths["manifest"],
    )
