#!/usr/bin/env python3
"""Build the canonical 22-atom alanine phi/psi OPES TorchScript model.

All atom indices are zero-based in this Python source and correspond to the
GPU-Sampling ``tests/gpusampling/test-metad/model.xyz`` atom order:
phi=(4,6,8,14), psi=(6,8,14,16).  The matching PLUMED one-based definitions
are phi=(5,7,9,15), psi=(7,9,15,17).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from ase.io import read


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT.parents[1] if ROOT.name == "sampling" and ROOT.parent.name == "pydyn" else ROOT))

from pydyn.sampling.base import (  # noqa: E402
    OPESProcedure,
    OPESRectangularRegion,
    PeriodicTorsion,
    export_model_bundle,
    representative_inputs_from_atoms,
)


class AlaninePhiPsiOPES(OPESProcedure):
    def __init__(self, config: dict, flooding: bool):
        super().__init__(config)
        self.phi = PeriodicTorsion(torch.tensor([4, 6, 8, 14], dtype=torch.long))
        self.psi = PeriodicTorsion(torch.tensor([6, 8, 14, 16], dtype=torch.long))
        self.flooding: bool = flooding
        bounds_min = torch.tensor([-math.pi, -math.pi], dtype=torch.double)
        bounds_max = torch.tensor([math.pi, math.pi], dtype=torch.double)
        # PLUMED's alanine flooding example excludes the phi transition strip.
        self.transition_region = OPESRectangularRegion(
            torch.tensor([-0.6, -math.pi], dtype=torch.double),
            torch.tensor([0.7, math.pi], dtype=torch.double),
            bounds_min,
            bounds_max,
        )
        # Representative C7eq/source and C7ax/target rectangles.  Production
        # kinetics must audit these basin definitions for the selected force field.
        self.source_region = OPESRectangularRegion(
            torch.tensor([-2.2, 0.0], dtype=torch.double),
            torch.tensor([-0.5, 2.2], dtype=torch.double),
            bounds_min,
            bounds_max,
        )
        self.target_region = OPESRectangularRegion(
            torch.tensor([0.5, -2.2], dtype=torch.double),
            torch.tensor([2.2, 0.2], dtype=torch.double),
            bounds_min,
            bounds_max,
        )

    def _cal_cv(self, pos, cell, side_array):
        phi = self.phi(pos, cell).reshape(1)
        psi = self.psi(pos, cell).reshape(1)
        return torch.cat((phi, psi))

    def _cal_excluded_region(self, cv):
        if self.flooding:
            return self.transition_region(cv)
        return cv.sum() * 0.0

    def _cal_status(self, cv):
        if self.flooding:
            in_source = self.source_region(cv).to(torch.int64)
            in_target = self.target_region(cv).to(torch.int64)
            return in_target - in_source
        return torch.zeros((), dtype=torch.int64, device=cv.device)

    def _cal_committor(self, cv):
        if self.flooding:
            return torch.stack((self.source_region(cv), self.target_region(cv)))
        return torch.zeros((2,), dtype=cv.dtype, device=cv.device)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("structure", type=Path)
    result.add_argument("output", type=Path)
    result.add_argument("--mode", choices=("METAD", "EXPLORE"), default="METAD")
    result.add_argument("--temperature", type=float, default=300.0)
    result.add_argument("--barrier", type=float, default=0.5, help="eV")
    result.add_argument("--bias-factor", type=float, default=20.0)
    result.add_argument("--pace", type=int, default=500)
    result.add_argument("--sigma", type=float, nargs=2, default=(0.15, 0.15))
    result.add_argument("--adaptive", action="store_true")
    result.add_argument("--adaptive-sigma-stride", type=int)
    result.add_argument("--sigma-min", type=float, nargs=2, default=(0.01, 0.01))
    result.add_argument("--fixed-sigma", action="store_true")
    result.add_argument("--compression-threshold", type=float, default=1.0)
    result.add_argument("--kernel-cutoff", type=float)
    result.add_argument("--no-recursive-merge", action="store_true")
    result.add_argument("--no-zed", action="store_true")
    result.add_argument("--flooding", action="store_true")
    result.add_argument("--manifest", type=Path)
    result.add_argument("--formats", choices=("torchscript", "dual"), default="torchscript")
    result.add_argument("--neighbor-rc", type=float, default=6.0)
    result.add_argument("--max-neighbors", type=int, default=512)
    result.add_argument("--kernel-capacity", type=int, default=4096)
    return result


def main() -> None:
    args = parser().parse_args()
    atoms = read(args.structure)
    if len(atoms) != 22:
        raise ValueError(f"Canonical alanine model requires 22 atoms, got {len(atoms)}")
    if abs(float(torch.det(torch.tensor(atoms.cell.array, dtype=torch.double)))) < 1.0e-12:
        raise ValueError("Alanine structure needs the same nonsingular simulation cell used by GPUMD")
    opes = {
        "mode": args.mode,
        "temperature": args.temperature,
        "barrier": args.barrier,
        "bias_factor": args.bias_factor,
        "pace": args.pace,
        "sigma": "ADAPTIVE" if args.adaptive else list(args.sigma),
        "sigma_min": list(args.sigma_min),
        "fixed_sigma": args.fixed_sigma,
        "compression_threshold": args.compression_threshold,
        "recursive_merge": not args.no_recursive_merge,
        "no_zed": args.no_zed,
        "calc_work": True,
        "periodic_min": [-math.pi, -math.pi],
        "periodic_max": [math.pi, math.pi],
    }
    if args.adaptive_sigma_stride is not None:
        opes["adaptive_sigma_stride"] = args.adaptive_sigma_stride
    if args.kernel_cutoff is not None:
        opes["kernel_cutoff"] = args.kernel_cutoff
    config = {"Settings": {"cv_size": 2}, "OPES": opes}
    model = AlaninePhiPsiOPES(config, flooding=args.flooding).double().eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    science = {
        "cv_components": [
            {
                "index": 0, "name": "phi", "unit": "radian",
                "level": "structure", "periodic": True,
                "period_min": -torch.pi, "period_max": torch.pi,
                "reducer": "none",
            },
            {
                "index": 1, "name": "psi", "unit": "radian",
                "level": "structure", "periodic": True,
                "period_min": -torch.pi, "period_max": torch.pi,
                "reducer": "none",
            },
        ],
        "phi_zero_based": [4, 6, 8, 14],
        "psi_zero_based": [6, 8, 14, 16],
        "phi_plumed_one_based": [5, 7, 9, 15],
        "psi_plumed_one_based": [7, 9, 15, 17],
        "flooding": args.flooding,
        "config": config,
    }
    if args.formats == "torchscript":
        torch.jit.save(torch.jit.script(model), str(args.output))
        reloaded = torch.jit.load(str(args.output), map_location="cpu")
        state = reloaded.initialize_state(32)
        if state["opes_kernel_centers"].shape != (32, 2):
            raise RuntimeError("Saved OPES model failed state initialization")
        manifest = args.manifest or args.output.with_suffix(".json")
        manifest.write_text(
            json.dumps({"schema": "pygas-alanine-opes-model-v1", **science}, indent=2),
            encoding="utf-8",
        )
    else:
        model = model.to("cuda")
        example = representative_inputs_from_atoms(
            model, atoms, route="opes", neighbor_rc=args.neighbor_rc,
            opes_capacity=args.kernel_capacity, device="cuda",
        )
        bundle = export_model_bundle(
            model, example, args.output.with_suffix(""), route="opes",
            formats=("torchscript", "aoti"), deployment_backend="aoti",
            neighbor_rc=args.neighbor_rc, max_neighbors=args.max_neighbors,
            scientific_metadata=science, build_source=__file__,
            structure=args.structure,
        )
        manifest = bundle.manifest
    print(f"Saved {args.output}")
    print(f"Saved {manifest}")


if __name__ == "__main__":
    main()
