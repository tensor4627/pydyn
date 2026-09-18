#!/usr/bin/env python3
"""Write a complete GPU-Sampling GAScfg.yaml and report the run.in line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--mode", choices=("bias", "cvonly", "path", "ffs", "opes"), required=True)
    parser.add_argument("--model", default="GASCVModel.pt")
    parser.add_argument("--gaussian")
    parser.add_argument("--cv-size", type=int, required=True)
    parser.add_argument("--neighbor-rc", type=float, required=True)
    parser.add_argument("--max-neighbors", type=int, required=True)
    parser.add_argument("--max-cv-nums", type=int, default=10000)
    parser.add_argument("--cv-storage-interval", type=int, default=500)
    parser.add_argument("--cv-change-interval", type=int, default=1)
    parser.add_argument("--cv-log-interval", type=int, default=10)
    parser.add_argument("--debug-interval", type=int, default=0)
    parser.add_argument("--target-stage", type=int, default=1)
    parser.add_argument("--cv-log-path", default=None)
    parser.add_argument("--opes-max-kernels", type=int, default=4096)
    parser.add_argument("--opes-state-interval", type=int, default=50000)
    parser.add_argument("--opes-state-path", default="OPES_STATE.pt")
    parser.add_argument("--opes-kernels-path", default="OPES_KERNELS")
    parser.add_argument("--opes-stop-on-status", action="store_true")
    parser.add_argument("--opes-stop-status", type=int, default=0)
    parser.add_argument("--opes-restart")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (args.model.endswith(".pt") or args.model.endswith(".pt2")):
        raise ValueError("GPU-Sampling run.in model must end in .pt or .pt2; pass manifests only to offline tools")

    positive = {
        "cv-size": args.cv_size,
        "neighbor-rc": args.neighbor_rc,
        "max-neighbors": args.max_neighbors,
        "max-cv-nums": args.max_cv_nums,
        "cv-storage-interval": args.cv_storage_interval,
        "cv-change-interval": args.cv_change_interval,
        "cv-log-interval": args.cv_log_interval,
    }
    bad = [name for name, value in positive.items() if value <= 0]
    if bad:
        raise ValueError("values must be positive: " + ", ".join(bad))
    if args.debug_interval < 0:
        raise ValueError("debug-interval must be nonnegative")
    if args.opes_max_kernels <= 0 or args.opes_state_interval < 0:
        raise ValueError("opes-max-kernels must be positive and opes-state-interval nonnegative")
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite")

    n_atoms = len(read(args.structure))
    lines = [
        "# Generated for the deployed GPUMD GPU-Sampling interface",
        f"max_cv_nums: {args.max_cv_nums}",
        f"cv_size: {args.cv_size}",
        f"cv_storage_interval: {args.cv_storage_interval}",
        f"cv_change_interval: {args.cv_change_interval}",
        f"cv_log_interval: {args.cv_log_interval}",
        f"neighbor_rc: {args.neighbor_rc}",
        f"max_neighbors: {args.max_neighbors}",
        f"n_atoms: {n_atoms}",
        f"debug_interval: {args.debug_interval}",
        f"cv_log_path: {args.cv_log_path or ('OPES_COLVAR' if args.mode == 'opes' else 'GASCVlog.txt')}",
    ]
    warnings: list[str] = []
    if args.mode in {"path", "ffs"}:
        lines.append(f"target_stage: {args.target_stage}")
        warnings.append("current PSConfig reads target_stage only when MetaCell is present")
        warnings.append("verify Path/FFS stopping semantics in the exact C++ build")
    if args.mode == "opes":
        lines.extend(
            [
                f"opes_max_kernels: {args.opes_max_kernels}",
                f"opes_state_interval: {args.opes_state_interval}",
                f"opes_state_path: {args.opes_state_path}",
                f"opes_kernels_path: {args.opes_kernels_path}",
                f"opes_stop_on_status: {'true' if args.opes_stop_on_status else 'false'}",
                f"opes_stop_status: {args.opes_stop_status}",
            ]
        )
        warnings.append("OPES PACE and scientific parameters are embedded in the selected artifact and manifest")
        warnings.append("Use the independent OPES key; GASMD/MetaD state files are not compatible")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.mode in {"bias", "cvonly"}:
        parts = ["GASMD", args.model, output.name]
        if args.gaussian:
            parts.append(args.gaussian)
    elif args.mode == "opes":
        parts = ["OPES", args.model, output.name]
        if args.opes_restart:
            parts.append(args.opes_restart)
    elif args.mode == "path":
        parts = ["PathSampling", args.model, output.name]
    else:
        parts = ["FFSampling", args.model, output.name]
    print(json.dumps({"config": str(output.resolve()), "run_in": " ".join(parts), "warnings": warnings}, indent=2))


if __name__ == "__main__":
    main()
