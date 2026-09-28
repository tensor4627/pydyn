#!/usr/bin/env python3
"""Validate a saved pyGAS TorchScript/AOTI model against Python/C++ ABIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base.artifact import ArtifactRunner, initial_opes_state_from_manifest


def infer_cv_size(model: torch.jit.ScriptModule) -> int | None:
    if hasattr(model, "opes_metadata"):
        metadata = getattr(model, "opes_metadata")
        if isinstance(metadata, torch.Tensor) and metadata.numel() >= 2:
            return int(round(float(metadata.reshape(-1)[1].item())))
    if hasattr(model, "cv_size"):
        try:
            return int(getattr(model, "cv_size"))
        except (TypeError, ValueError):
            pass
    if hasattr(model, "cv_dim"):
        try:
            return int(getattr(model, "cv_dim"))
        except (TypeError, ValueError):
            pass
    matches: list[int] = []
    for _, module in model.named_modules():
        if hasattr(module, "sigma"):
            sigma = getattr(module, "sigma")
            if isinstance(sigma, torch.Tensor):
                matches.append(int(sigma.numel()))
    return matches[0] if matches and len(set(matches)) == 1 else None


def build_side_array(atoms, cutoff: float, device: torch.device) -> torch.Tensor:
    i, j = neighbor_list("ij", atoms, cutoff, self_interaction=False)
    edges = np.column_stack((i, j)).astype(np.int64, copy=False)
    return torch.as_tensor(edges, device=device, dtype=torch.int64).reshape(-1, 2)


def load_history(
    path: str | None,
    cv_size: int,
    history_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if path:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] < cv_size + 1:
            raise ValueError(f"history needs at least {cv_size + 1} columns, got {data.shape[1]}")
        bias = data[:, 0]
        cv = data[:, 1 : cv_size + 1]
        return (
            torch.as_tensor(cv, device=device, dtype=dtype),
            torch.as_tensor(bias, device=device, dtype=dtype),
            int(data.shape[0]),
        )
    cv = torch.zeros((history_size, cv_size), device=device, dtype=dtype)
    bias = torch.zeros((history_size,), device=device, dtype=dtype)
    return cv, bias, history_size


def tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    detached = value.detach()
    summary: dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": int(detached.numel()),
    }
    if detached.numel() and (detached.is_floating_point() or detached.is_complex()):
        summary["finite"] = bool(torch.isfinite(detached).all().item())
    return summary


def require_finite(outputs: dict[str, torch.Tensor]) -> None:
    for key, value in outputs.items():
        if value.is_floating_point() and value.numel() and not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"output {key!r} contains NaN or Inf")


def classify(outputs: dict[str, torch.Tensor], requested: str) -> str:
    if requested != "auto":
        return requested
    if {"opes_state_scalars", "opes_kernel_centers", "opes_zed", "opes_nker"}.issubset(outputs):
        return "opes"
    if "status" in outputs and "commitor" in outputs:
        return "monitor"
    if {"cv_now", "bias", "forces", "virial"}.issubset(outputs):
        # Bias and CV-only models deliberately share the GASMD dictionary ABI.
        # Inferring CV-only from an initially zero MetaD bias would be unsafe.
        return "bias"
    raise ValueError(f"cannot classify output keys: {sorted(outputs)}")


def validate(mode: str, outputs: dict[str, torch.Tensor], n_atoms: int, cv_size: int) -> list[str]:
    warnings: list[str] = []
    if mode == "monitor":
        required = {"status", "commitor"}
        missing = required.difference(outputs)
        if missing:
            raise ValueError(f"monitor output missing keys: {sorted(missing)}")
        if outputs["status"].numel() != 1:
            raise ValueError("monitor status must contain exactly one value")
        commitor = outputs["commitor"]
        if commitor.ndim != 1 or commitor.numel() != cv_size:
            raise ValueError(f"commitor must have shape ({cv_size},), got {tuple(commitor.shape)}")
        if commitor.dtype != torch.float64:
            warnings.append("GPUMD monitor logging expects a float64 commitor tensor")
        warnings.append("deployed Path/FFS target-stage routing must be verified in a real C++ smoke test")
    else:
        required = {"cv_now", "bias", "forces", "virial"}
        missing = required.difference(outputs)
        if missing:
            raise ValueError(f"{mode} output missing keys: {sorted(missing)}")
        if outputs["cv_now"].numel() != cv_size:
            raise ValueError(f"cv_now has {outputs['cv_now'].numel()} values; expected {cv_size}")
        if outputs["bias"].numel() != 1:
            raise ValueError("bias must contain exactly one value")
        if tuple(outputs["forces"].shape) != (n_atoms, 3):
            raise ValueError(f"forces must have shape ({n_atoms}, 3)")
        if outputs["virial"].ndim != 1 or outputs["virial"].numel() != 9:
            raise ValueError("GPUMD bias/CV-only virial must be a flat nine-value tensor")
        if mode == "cvonly":
            if bool(torch.count_nonzero(outputs["bias"]).item()):
                raise ValueError("CV-only bias must be zero")
            warnings.append("CV-only uses the GASMD zero-bias route; it is not a Path/FFS monitor")
        if mode == "opes":
            required_opes = {
                "opes_kernel_centers",
                "opes_kernel_sigmas",
                "opes_kernel_heights",
                "opes_state_scalars",
                "opes_sigma0",
                "opes_av_cv",
                "opes_av_m2",
                "opes_state_metadata",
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
            }
            missing_opes = required_opes.difference(outputs)
            if missing_opes:
                raise ValueError(f"OPES output missing keys: {sorted(missing_opes)}")
            centers = outputs["opes_kernel_centers"]
            sigmas = outputs["opes_kernel_sigmas"]
            heights = outputs["opes_kernel_heights"]
            scalars = outputs["opes_state_scalars"]
            if centers.ndim != 2 or centers.shape[1] != cv_size:
                raise ValueError(f"OPES centers must have shape (capacity, {cv_size})")
            if sigmas.shape != centers.shape or heights.shape != (centers.shape[0],):
                raise ValueError("OPES kernel center/sigma/height capacities are inconsistent")
            if scalars.ndim != 1 or scalars.numel() < 14:
                raise ValueError("OPES state_scalars must contain the v1 14-value state")
            if int(round(float(scalars[13].item()))) != 1:
                raise ValueError("Unsupported OPES state version")
            metadata = outputs["opes_state_metadata"]
            if metadata.ndim != 1 or metadata.numel() != 18 + 4 * cv_size:
                raise ValueError(
                    f"OPES state metadata must have {18 + 4 * cv_size} values"
                )
            if int(round(float(metadata[0].item()))) != 1:
                raise ValueError("Unsupported OPES metadata version")
            for key in ("opes_sigma0", "opes_av_cv", "opes_av_m2", "opes_last_sigma"):
                if outputs[key].shape != (cv_size,):
                    raise ValueError(f"{key} must have shape ({cv_size},)")
            for key in (
                "opes_probability",
                "opes_rct",
                "opes_zed",
                "opes_neff",
                "opes_nker",
                "opes_work",
                "opes_deposited",
                "opes_merge_count",
                "opes_last_height",
                "opes_logweight",
                "opes_extra_bias",
                "opes_excluded",
                "status",
            ):
                if outputs[key].numel() != 1:
                    raise ValueError(f"{key} must be scalar")
            if outputs["committor"].ndim != 1:
                raise ValueError("OPES flooding committor must be one-dimensional")
            warnings.append("OPES uses the independent GPU-Sampling OPES key, never GASMD/MetaD")
            warnings.append("Run an exact checkpoint/restart smoke test in the deployed CUDA build")
    require_finite(outputs)
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("structure")
    parser.add_argument("--mode", choices=("auto", "bias", "monitor", "cvonly", "opes"), default="auto")
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--cv-size", type=int)
    parser.add_argument("--history")
    parser.add_argument("--history-size", type=int, default=0)
    parser.add_argument("--kernel-capacity", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.cutoff <= 0 or args.history_size < 0 or args.kernel_capacity <= 0:
        raise ValueError("cutoff/kernel-capacity must be positive and history-size nonnegative")
    device = torch.device(args.device)
    dtype = torch.float64
    runner = ArtifactRunner(args.model, device=device)
    model = runner.model
    cv_size = args.cv_size or runner.cv_size or infer_cv_size(model)
    if not cv_size or cv_size < 1:
        raise ValueError("cannot infer cv-size; pass --cv-size")

    atoms = read(args.structure)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) < 1.0e-12:
        raise ValueError("structure cell is singular; provide the simulation cell used by the model")
    side_array = build_side_array(atoms, args.cutoff, device)
    inputs = {
        "positions": torch.as_tensor(atoms.positions, device=device, dtype=dtype),
        "cell": torch.as_tensor(cell, device=device, dtype=dtype),
        "side_array": side_array,
    }
    manifest_route = runner.route
    if args.mode == "opes" or manifest_route == "opes" or (
        args.mode == "auto" and hasattr(model, "opes_metadata")
    ):
        if runner.backend == "aoti":
            state = initial_opes_state_from_manifest(
                runner.manifest, args.kernel_capacity, device=device, dtype=dtype
            )
        else:
            state = model.initialize_state(args.kernel_capacity)
        inputs.update({str(key): value for key, value in state.items()})
        inputs["opes_step"] = torch.tensor(0, device=device, dtype=torch.int64)
    else:
        cv_traj, bias_traj, saved = load_history(
            args.history, cv_size, args.history_size, device, dtype
        )
        inputs.update(
            {
                "cv_traj": cv_traj,
                "bias_traj": bias_traj,
                "saved_cv_nums": torch.tensor(saved, device=device, dtype=torch.int32),
            }
        )
    outputs = runner(inputs)
    requested_mode = (
        manifest_route if args.mode == "auto" and manifest_route else args.mode
    )
    mode = classify(outputs, requested_mode)
    warnings = validate(mode, outputs, len(atoms), cv_size)
    if mode == "opes":
        pace = 1
        if hasattr(model, "opes_metadata"):
            pace = int(round(float(model.opes_metadata.reshape(-1)[2].item())))
        next_inputs = {
            "positions": inputs["positions"],
            "cell": inputs["cell"],
            "side_array": inputs["side_array"],
            "opes_step": torch.tensor(pace, device=device, dtype=torch.int64),
        }
        for key in (
            "opes_kernel_centers",
            "opes_kernel_sigmas",
            "opes_kernel_heights",
            "opes_state_scalars",
            "opes_sigma0",
            "opes_av_cv",
            "opes_av_m2",
            "opes_state_metadata",
        ):
            next_inputs[key] = outputs[key]
        second = runner(next_inputs)
        validate("opes", second, len(atoms), cv_size)
        if not bool(second["opes_state_scalars"][10].item() == 0):
            raise ValueError("OPES first-update flag did not advance")
        outputs = second
    if args.mode == "auto" and mode == "bias":
        warnings.append("bias and CV-only share the GASMD ABI; rerun with --mode cvonly to enforce zero-bias semantics")
    if not bool(np.all(atoms.pbc)):
        warnings.append("PCVectorLB wraps all three axes; partial/nonperiodic parity needs an explicit test")
    result = {
        "ok": True,
        "mode": mode,
        "model": str(Path(args.model).resolve()),
        "structure": str(Path(args.structure).resolve()),
        "n_atoms": len(atoms),
        "cv_size": cv_size,
        "cutoff": args.cutoff,
        "n_edges": int(side_array.shape[0]),
        "kernel_capacity": args.kernel_capacity if mode == "opes" else None,
        "outputs": {key: tensor_summary(value) for key, value in outputs.items()},
        "warnings": warnings,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
