"""Run independent fixed-cell NEP trajectories on one GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('structure', 'model', 'library', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--replicas', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--dt', type=float, required=True, help='picoseconds')
    parser.add_argument('--temperatures', type=float, nargs='+', required=True,
                        help='one temperature in kelvin or one per replica')
    parser.add_argument('--ensemble', choices=('nve', 'nhc', 'berendsen'), default='nhc')
    parser.add_argument('--t-tau', type=float, help='thermostat time in picoseconds')
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--skin', type=float, default=.3, help='angstrom')
    args = parser.parse_args()
    if args.replicas < 1 or args.steps < 0 or len(args.temperatures) not in (1, args.replicas):
        parser.error('replicas must be positive, steps nonnegative, and temperatures one or one per replica')
    if args.ensemble != 'nve' and args.t_tau is None:
        parser.error('NVT requires --t-tau')

    import cupy as cp
    from ase.io import read, write
    from pydyn import State, SimulationContext
    from pydyn.dynamics import (Simulation, ParallelSimulation, MaxwellBoltzmannDistribution,
                                VelocityVerlet, NVTNoseHoover, NVTBerendsen)
    from pydyn.forces import NEPBatch, ForceEvaluator

    atoms = read(args.structure)
    states = [State().from_atoms(atoms.copy()) for _ in range(args.replicas)]
    temperatures = args.temperatures * args.replicas if len(args.temperatures) == 1 else args.temperatures
    contexts = [SimulationContext(target_temp=temperature, constraints=[]) for temperature in temperatures]
    for index, (state, context) in enumerate(zip(states, contexts)):
        cp.random.seed(args.seed + index)
        MaxwellBoltzmannDistribution().initialize(state, context.resolve(step=0, time=0.))

    batch = NEPBatch(args.model, states, library=args.library, skin=args.skin)
    simulations = []
    for state, context, provider in zip(states, contexts, batch.models):
        evaluator = ForceEvaluator.from_model(provider)
        if args.ensemble == 'nve':
            ensemble = VelocityVerlet(evaluator)
        elif args.ensemble == 'nhc':
            ensemble = NVTNoseHoover(args.t_tau, evaluator)
        else:
            ensemble = NVTBerendsen(args.t_tau, evaluator)
        simulations.append(Simulation(state, context, args.dt, [], ensemble))

    args.output.mkdir(parents=True, exist_ok=False)
    group = ParallelSimulation(simulations, batch)
    try:
        group.run(args.steps)
        for index, sim in enumerate(simulations):
            directory = args.output / f'replica-{index}'
            directory.mkdir()
            write(directory / 'final.extxyz', sim.state.to_atoms())
        receipt = {
            'physical_id': 'NEP:sha256:' + hashlib.sha256(args.model.read_bytes()).hexdigest(),
            'replicas': args.replicas,
            'step_counts': [sim.step_count for sim in simulations],
            'dt_ps': args.dt,
            'temperatures_K': temperatures,
            'batch_backend': batch.backend,
            'native_evaluations': batch.evaluation_count,
        }
        (args.output / 'run.json').write_text(json.dumps(receipt, indent=2) + '\n')
    except BaseException:
        try:
            group.finalize()
        except Exception:
            pass
        raise
    else:
        group.finalize()


if __name__ == '__main__':
    main()
