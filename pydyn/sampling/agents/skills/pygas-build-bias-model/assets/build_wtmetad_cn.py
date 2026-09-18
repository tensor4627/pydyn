"""Minimal WTMetaD template; replace every scientific choice before use."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base import (
    CoordNum, LessThanCubic, PCVectorLB, WTMetaDGaussianBias, WTMetaDProcedure,
    export_model_bundle, representative_inputs_from_atoms,
)


class CoordinationWTMetaD(WTMetaDProcedure):
    def __init__(self, n_atoms: int, sigma: float, weight: float, temp: float, gamma: float):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        self.metad = WTMetaDGaussianBias(
            sigma=torch.tensor([sigma], dtype=torch.double),
            weight=torch.tensor([weight], dtype=torch.double),
            scale=torch.tensor([1.0], dtype=torch.double),
            temp=temp,
            bias_factor=gamma,
        )
        self.cv_dim = 1

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        vectors = self.neighbor(pos, cell, side_array)
        now_cv = self.coordination(vectors, side_array).mean().reshape(1)
        bias = self.metad(now_cv, cv_traj, bias_traj)
        return bias + 0.0 * pos.sum() + 0.0 * cell.sum(), now_cv.detach().clone()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--temp", type=float, required=True)
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--formats", choices=("torchscript", "dual"), default="torchscript")
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--max-neighbors", type=int, default=256)
    parser.add_argument("--history-capacity", type=int, default=10000)
    args = parser.parse_args()

    atoms = read(args.structure)
    model = CoordinationWTMetaD(len(atoms), args.sigma, args.weight, args.temp, args.gamma)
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
                "energy_unit": "eV",
                "temperature_unit": "K",
            },
            build_source=__file__, structure=args.structure,
        )
        print(f"Saved {bundle.manifest}")


if __name__ == "__main__":
    main()
