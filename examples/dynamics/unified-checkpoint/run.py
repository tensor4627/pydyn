"""Run or resume copper NVE using one complete PyDyn checkpoint."""

import argparse
from pathlib import Path

import cupy as cp
from ase.build import bulk

from pydyn.context import SimulationContext
from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel, ForceEvaluator
from pydyn.observers import TableLogger, TrajectoryWriter
from pydyn.state import State


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-steps", type=positive_integer, required=True)
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-interval", type=positive_integer, default=4)
    args = parser.parse_args()

    output_dir = args.output_dir
    latest = output_dir / "latest.npz"
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    state = State().from_atoms(atoms)
    sim = Simulation(
        state=state,
        context=SimulationContext(target_temp=300.0),
        dt=0.001,
        initializer=[MaxwellBoltzmannDistribution()],
        ensemble=VelocityVerlet(ForceEvaluator.from_model(EMTForceModel())),
        observers=[
            TableLogger(
                output_dir / "thermo.tsv",
                {"temperature_K": lambda driver: driver.conditions.get_temperature(driver.state)},
                interval=2,
                include_time=False,
            ),
            TrajectoryWriter(output_dir / "trajectory.xyz", interval=2),
        ],
    )
    sim.checkpoint_every(args.checkpoint_interval, latest)
    if args.restart is None:
        cp.random.seed(2026)
    else:
        sim.restore_checkpoint(args.restart)
    try:
        remaining = args.total_steps - sim.step_count
        if remaining < 0:
            parser.error("--total-steps precedes the checkpoint step")
        if remaining:
            sim.run(remaining)
        sim.save_checkpoint(latest)
        print(f"Completed {sim.step_count} steps ({sim.time:.6f} ps): {latest}")
    finally:
        sim.finalize()


if __name__ == "__main__":
    main()
