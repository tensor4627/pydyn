"""Minimal harmonic-umbrella template; replace every scientific choice."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base import (
    CoordNum, FlexibleWallBias, LessThanCubic, MetaDProcedure, PCVectorLB,
    export_model_bundle, representative_inputs_from_atoms,
)


class CoordinationUmbrella(MetaDProcedure):
    def __init__(self, n_atoms: int, center: float, force_constant: float):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        c = torch.tensor([center], dtype=torch.double)
        k = torch.tensor([force_constant], dtype=torch.double)
        z = torch.zeros(1, dtype=torch.double)
        self.umbrella = FlexibleWallBias(c, c, k, k, z, z, interval=1, lgrow=0, ugrow=0)
        self.cv_dim = 1

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        vectors = self.neighbor(pos, cell, side_array)
        now_cv = self.coordination(vectors, side_array).mean().reshape(1)
        bias = self.umbrella(now_cv, cv_traj)
        return bias + 0.0 * pos.sum() + 0.0 * cell.sum(), now_cv.detach().clone()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--center", type=float, required=True)
    parser.add_argument("--force-constant", type=float, required=True)
    parser.add_argument("--formats", choices=("torchscript", "dual"), default="torchscript")
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--max-neighbors", type=int, default=256)
    parser.add_argument("--history-capacity", type=int, default=10000)
    args = parser.parse_args()

    atoms = read(args.structure)
    model = CoordinationUmbrella(len(atoms), args.center, args.force_constant)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.formats == "torchscript":
        torch.jit.script(model.to(device="cpu", dtype=torch.double).eval()).save(str(output))
        print(f"Saved {output}")
    else:
        model = model.to(device="cuda", dtype=torch.double).eval()
        example = representative_inputs_from_atoms(
            model, atoms, route="bias", neighbor_rc=args.cutoff,
            history_capacity=args.history_capacity, device="cuda",
        )
        bundle = export_model_bundle(
            model, example, output.with_suffix(""), route="bias",
            formats=("torchscript", "aoti"), deployment_backend="aoti",
            neighbor_rc=args.cutoff, max_neighbors=args.max_neighbors,
            scientific_metadata={
                "cv_components": [{
                    "index": 0, "name": "mean_coordination",
                    "unit": "dimensionless_count", "level": "structure",
                    "periodic": False, "period_min": None, "period_max": None,
                    "reducer": "mean_atoms",
                }],
                "umbrella": {
                    "center": args.center,
                    "force_constant": args.force_constant,
                    "energy_unit": "eV",
                },
            },
            build_source=__file__, structure=args.structure,
        )
        print(f"Saved {bundle.manifest}")


if __name__ == "__main__":
    main()
