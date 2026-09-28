"""Minimal CV-only coordination template; replace every scientific choice."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parents[1] if REPO_ROOT.name == "sampling" and REPO_ROOT.parent.name == "pydyn" else REPO_ROOT))

from pydyn.sampling.base import (
    CVOnlyProcedure, CoordNum, LessThanCubic, PCVectorLB,
    export_model_bundle, representative_inputs_from_atoms,
)


class CoordinationCVOnly(CVOnlyProcedure):
    def __init__(self, n_atoms: int, per_atom: bool):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        self.per_atom = per_atom
        self.cv_dim = n_atoms if per_atom else 1

    def _cal_cv(self, pos, cell, side_array):
        vectors = self.neighbor(pos, cell, side_array)
        values = self.coordination(vectors, side_array)
        if self.per_atom:
            return values
        return values.mean().reshape(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--level", choices=("structure", "atom"), default="structure")
    parser.add_argument("--formats", choices=("torchscript", "dual"), default="torchscript")
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--max-neighbors", type=int, default=256)
    args = parser.parse_args()

    atoms = read(args.structure)
    model = CoordinationCVOnly(len(atoms), per_atom=args.level == "atom")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.formats == "torchscript":
        torch.jit.script(model.to(device="cpu", dtype=torch.double).eval()).save(str(output))
        print(f"Saved {output}")
    else:
        model = model.to(device="cuda", dtype=torch.double).eval()
        example = representative_inputs_from_atoms(
            model, atoms, route="cvonly", neighbor_rc=args.cutoff, device="cuda"
        )
        bundle = export_model_bundle(
            model, example, output.with_suffix(""), route="cvonly",
            formats=("torchscript", "aoti"), deployment_backend="aoti",
            neighbor_rc=args.cutoff, max_neighbors=args.max_neighbors,
            scientific_metadata={
                "cv_components": [
                    {
                        "index": index,
                        "name": f"coordination_{index}" if args.level == "atom" else "mean_coordination",
                        "unit": "dimensionless_count",
                        "level": args.level,
                        "periodic": False,
                        "period_min": None,
                        "period_max": None,
                        "reducer": "none" if args.level == "atom" else "mean_atoms",
                    }
                    for index in range(model.cv_dim)
                ]
            },
            build_source=__file__, structure=args.structure,
        )
        print(f"Saved {bundle.manifest}")


if __name__ == "__main__":
    main()
