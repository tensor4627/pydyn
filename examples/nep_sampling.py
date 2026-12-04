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
from pygas.base.combine import MetaDProcedure
from pygas.base.neighbor import PCVectorLB
from pygas.pydyn import PyGASForceModel, save_checkpoint
from pygas.runtime import SamplingConfig

from pydyn.state import State
from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
from pydyn.forces.nep_force import NEPForceModel
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.neighbors import SharedNeighborList


class MeanDistanceUmbrella(MetaDProcedure):
    def __init__(self, center: float, stiffness: float):
        super().__init__()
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
    p.add_argument("--neighbor-mode", choices=("shared", "pydyn", "gpumd"), default="shared")
    args = p.parse_args()
    if args.stiffness < 0 or args.steps <= 0:
        p.error("stiffness must be nonnegative and steps positive")
    atoms = read(args.structure)
    state = State()
    state.from_atoms(atoms)
    cp.random.seed(args.seed)
    physical = NEPForceModel(args.model, library=args.library,
                            neighbor_backend="gpumd" if args.neighbor_mode == "gpumd" else "pydyn")
    config = SamplingConfig("static", tuple(int(z) for z in atoms.numbers), 1,
                            args.cutoff, args.max_neighbors)
    model = MeanDistanceUmbrella(args.center, args.stiffness)
    bias = PyGASForceModel(model, config, CudaNeighborList(len(atoms), args.max_neighbors, args.cutoff),
                          log_dir=args.output / "logs")
    neighbors = (SharedNeighborList.bind({"nep": physical, "sampling": bias})
                 if args.neighbor_mode == "shared" else None)
    evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(
        {"physical": physical, "bias": bias}))
    sim = Simulation(state, SimulationContext(target_temp=args.temperature), args.dt,
                     [MaxwellBoltzmannDistribution()], VelocityVerlet(evaluator), hooks=[bias])
    try:
        sim.run(args.steps)
        physical_id = "NEP:" + hashlib.sha256(args.model.read_bytes()).hexdigest()
        save_checkpoint(sim, args.output / "checkpoint.pt", physical_id=physical_id)
    finally:
        sim.finalize()
    print(f"Completed {sim.step_count} steps; CV={bias.runtime.current['cv_now'].tolist()}")
    if neighbors is not None:
        print(f"Shared neighbors: {neighbors.rebuild_count} builds, {neighbors.geometry_count} geometry refreshes")


if __name__ == "__main__":
    main()
