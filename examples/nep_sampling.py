"""Native Python CV + NEP NVE example; all scientific settings are explicit.

The CV is the mean length of all directed MIC edges inside the supplied cutoff.
It is discontinuous at neighbor entry/exit: choose a suitable CV for production.
"""
import argparse
import hashlib
from pathlib import Path

import cupy as cp
import torch
from ase.io import read

from pydyn.state import State
from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
from pydyn.forces.nep_force import NEPForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.sampling import SamplingConfig, PyGASForceModel, BiasedForceEvaluator, save_checkpoint
from pydyn.sampling.base.combine import MetaDProcedure
from pydyn.sampling.base.neighbor import PCVectorLB


class MeanDistanceUmbrella(MetaDProcedure):
    def __init__(self, center: float, stiffness: float):
        super().__init__({})
        self.cv_dim = 1
        self.center = center
        self.stiffness = stiffness
        self.vectors = PCVectorLB(internal_dtype=None)

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        lengths = torch.linalg.vector_norm(self.vectors(pos, cell, side_array), dim=1)
        cv = (lengths.sum() / torch.ones_like(lengths).sum().clamp(min=1)).reshape(1)
        bias = 0.5 * self.stiffness * (cv - self.center).square().sum()
        return bias + 0.0 * (pos.sum() + cell.sum()), cv.detach()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("structure", "model", "library", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("center", "stiffness", "cutoff", "temperature", "dt"):
        p.add_argument("--" + name, type=float, required=True)
    p.add_argument("--max-neighbors", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.stiffness < 0 or args.steps <= 0:
        p.error("stiffness must be nonnegative and steps positive")
    atoms = read(args.structure)
    state = State()
    state.from_atoms(atoms)
    cp.random.seed(args.seed)
    physical = NEPForceModel(args.model, library=args.library)
    config = SamplingConfig("static", tuple(int(z) for z in atoms.numbers), 1,
                            args.cutoff, args.max_neighbors)
    model = MeanDistanceUmbrella(args.center, args.stiffness)
    bias = PyGASForceModel(model, config, CudaNeighborList(len(atoms), args.max_neighbors, args.cutoff),
                          log_dir=args.output / "logs")
    evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
    sim = Simulation(state, SimulationContext(target_temp=args.temperature), args.dt,
                     [MaxwellBoltzmannDistribution()], VelocityVerlet(evaluator), hooks=[bias])
    sim.run(args.steps)
    physical_id = "NEP:" + hashlib.sha256(args.model.read_bytes()).hexdigest()
    save_checkpoint(sim, bias, args.output / "checkpoint.json", physical_id=physical_id)
    sim.finalize()
    print(f"Completed {sim.step_count} steps; CV={bias.runtime.current['cv_now'].tolist()}")


if __name__ == "__main__":
    main()
