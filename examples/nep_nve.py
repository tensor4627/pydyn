"""Run native GPUMD NEP through PyDyn (Linux/WSL CUDA)."""
import argparse
from ase.io import read
from pydyn import State, SimulationContext, NEPForceModel, ForceEvaluator
from pydyn.dynamics import Simulation, OptimizedVelocityVerlet, MaxwellBoltzmannDistribution


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structure", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--library", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=300)
    p.add_argument("--dt-fs", type=float, default=1)
    args = p.parse_args()
    if args.steps < 1 or args.dt_fs <= 0 or args.temperature < 0:
        p.error("Require positive steps/timestep and nonnegative temperature")
    state = State().from_atoms(read(args.structure))
    model = NEPForceModel(args.model, library=args.library, fixed_cell=True)
    simulation = Simulation(
        state, SimulationContext(target_temp=args.temperature, constraints=[]),
        args.dt_fs*0.001, [MaxwellBoltzmannDistribution(target_temp=args.temperature)],
        OptimizedVelocityVerlet(ForceEvaluator.from_model(model)))
    simulation.run(args.steps)
    model.compute(state)
    print("Final potential energy (eV):", float(model.results["potential_energy"]))


if __name__ == "__main__":
    main()
