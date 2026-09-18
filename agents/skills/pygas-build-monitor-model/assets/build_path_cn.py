"""Minimal two-basin path-monitor template; replace scientific choices."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base import (
    CoordNum, LessThanCubic, PCVectorLB, TorchPathSampling,
    export_model_bundle, representative_inputs_from_atoms,
)


class CoordinationPathMonitor(TorchPathSampling):
    def __init__(self, n_atoms: int, basin_a_max: float, basin_b_min: float):
        super().__init__({})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        self.basin_a_max = basin_a_max
        self.basin_b_min = basin_b_min
        self.cv_dim = 1

    def _cal_commitor(self, pos, cell, side_array):
        vectors = self.neighbor(pos, cell, side_array)
        commitor = self.coordination(vectors, side_array).mean().reshape(1)
        zero = torch.zeros((), device=pos.device, dtype=torch.int64)
        minus_one = -torch.ones((), device=pos.device, dtype=torch.int64)
        plus_one = torch.ones((), device=pos.device, dtype=torch.int64)
        status = torch.where(commitor[0] <= self.basin_a_max, minus_one, zero)
        status = torch.where(commitor[0] >= self.basin_b_min, plus_one, status)
        return status, commitor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--basin-a-max", type=float, required=True)
    parser.add_argument("--basin-b-min", type=float, required=True)
    parser.add_argument("--formats", choices=("torchscript", "dual"), default="torchscript")
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--max-neighbors", type=int, default=256)
    args = parser.parse_args()

    if args.basin_a_max >= args.basin_b_min:
        raise ValueError("basin-a-max must be smaller than basin-b-min")
    atoms = read(args.structure)
    model = CoordinationPathMonitor(len(atoms), args.basin_a_max, args.basin_b_min)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.formats == "torchscript":
        torch.jit.script(model.to(device="cpu", dtype=torch.double).eval()).save(str(output))
        print(f"Saved {output}")
    else:
        model = model.to(device="cuda", dtype=torch.double).eval()
        example = representative_inputs_from_atoms(
            model, atoms, route="monitor", neighbor_rc=args.cutoff, device="cuda"
        )
        bundle = export_model_bundle(
            model, example, output.with_suffix(""), route="monitor",
            formats=("torchscript", "aoti"), deployment_backend="aoti",
            neighbor_rc=args.cutoff, max_neighbors=args.max_neighbors,
            scientific_metadata={
                "cv_components": [{
                    "index": 0, "name": "mean_coordination",
                    "unit": "dimensionless_count", "level": "structure",
                    "periodic": False, "period_min": None, "period_max": None,
                    "reducer": "mean_atoms",
                }],
                "monitor": {
                    "status_vocabulary": {"-1": "basin_a", "0": "transition", "1": "basin_b"},
                    "boundary_semantics": {
                        "basin_a": f"cv <= {args.basin_a_max}",
                        "basin_b": f"cv >= {args.basin_b_min}",
                    },
                },
            },
            build_source=__file__, structure=args.structure,
        )
        print(f"Saved {bundle.manifest}")


if __name__ == "__main__":
    main()
