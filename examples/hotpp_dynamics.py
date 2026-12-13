"""Small, configurable accelerated HotPP NVE/NVT/NPT example."""
import argparse
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='trusted eager torch.save(model) artifact')
    parser.add_argument('--structure', required=True)
    parser.add_argument('--ensemble', choices=('nve','nvt','npt'), default='nve')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--dt-fs', type=float, default=0.25)
    parser.add_argument('--temperature', type=float, default=300.)
    parser.add_argument('--pressure-gpa', type=float, default=0.)
    parser.add_argument('--t-tau-ps', type=float, default=0.1)
    parser.add_argument('--p-tau-ps', type=float, default=1.)
    parser.add_argument('--skin', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--chunk', type=int, default=5)
    parser.add_argument('--pause', type=float, default=1., help='seconds between chunks; 0 for uninterrupted MD')
    parser.add_argument('--outdir', type=Path, default=Path('outputs/hotpp-dynamics'))
    parser.add_argument('--resident', action='store_true', help='require a full native operator loop')
    parser.add_argument('--backend', choices=('fast', 'flash', 'fused', 'native_cuda'), default='fast')
    parser.add_argument('--inline-radial', action='store_true', help='opt in to inline radial interpolation (off by default)')
    parser.add_argument('--compensated', action='store_true', help='enable compensated HotPP projections')
    parser.add_argument('--no-compile', action='store_true', help='disable torch.compile, keep CUDA Graph')
    parser.add_argument('--edge-capacity', type=int, help='maximum directed edges for resident capture')
    parser.add_argument('--resume', type=Path, help='restore before preparing, then run --steps more steps')
    parser.add_argument('--checkpoint-every', type=int, help='replace outdir/latest.npz every N global steps')
    args = parser.parse_args()
    if (args.inline_radial or args.compensated) and args.backend == 'fast':
        parser.error('--inline-radial and --compensated require flash, fused or native_cuda')
    if args.edge_capacity is not None and not args.resident:
        parser.error('--edge-capacity requires --resident')
    if min(args.steps,args.chunk,args.dt_fs,args.temperature,args.t_tau_ps,args.p_tau_ps)<=0 or min(args.pause,args.skin)<0:
        parser.error('steps/chunk/dt/temperature/tau must be positive; pause/skin nonnegative')

    import cupy as cp
    import torch
    from ase.io import read, write
    from pydyn import State, SimulationContext, TargetStress, ForceEvaluator, OptimizedMiaoForceModel, VerletCudaNeighborList
    from pydyn.neighbors import SharedNeighborList
    from pydyn.dynamics import Simulation, VelocityVerlet, OptimizedVelocityVerlet, NVTNoseHoover, MTTKNPT, MaxwellBoltzmannDistribution
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cp.random.seed(args.seed)
    state = State().from_atoms(read(args.structure))
    properties = (POTENTIAL_ENERGY,FORCES,VIRIAL) if args.ensemble=='npt' else (POTENTIAL_ENERGY,FORCES)
    provider = OptimizedMiaoForceModel(
        None, model_file=args.model, runtime_properties=properties,
        backend=args.backend, radial_table="inline" if args.inline_radial else False,
        compensated=args.compensated,
        compile_model=not args.no_compile, resident_edge_capacity=args.edge_capacity,
    )
    if args.resident:
        SharedNeighborList.bind({"physical": provider}, skin=args.skin)
    else:
        provider.neighbor_list = VerletCudaNeighborList(state.N, 64, provider.cutoff, skin=args.skin)
    evaluator = ForceEvaluator.from_model(provider)
    context = SimulationContext(target_temp=args.temperature,constraints=[],
        target_stress=TargetStress.constant({'x':args.pressure_gpa,'y':args.pressure_gpa,'z':args.pressure_gpa},unit='GPa'))
    if args.ensemble=='nve':
        ensemble = VelocityVerlet(evaluator) if args.resident else OptimizedVelocityVerlet(evaluator)
    elif args.ensemble=='nvt':
        ensemble = NVTNoseHoover(t_tau=args.t_tau_ps,force_evaluator=evaluator)
    else:
        ensemble = MTTKNPT(t_tau=args.t_tau_ps,
            barostat=BarostatConfig(('x','y','z'),'xyz',p_tau=args.p_tau_ps),force_evaluator=evaluator)
    simulation = Simulation(state,context,args.dt_fs*0.001,
        [MaxwellBoltzmannDistribution(target_temp=args.temperature)],ensemble)
    args.outdir.mkdir(parents=True,exist_ok=True)
    if args.resume:
        simulation.restore_checkpoint(args.resume)
    if args.checkpoint_every is not None:
        simulation.checkpoint_every(args.checkpoint_every, args.outdir / 'latest.npz')
    if args.resident:
        report = simulation.prepare(backend="device")
        if report["execution_type"] != "resident":
            raise RuntimeError(f"HotPP resident unavailable: {report['fallbacks']}")
        print("resident", report["native_fragments"], "edge capacity", report["resident_edge_capacity"])
    mode = 'x' if args.resume else 'w'
    with (args.outdir/'thermo.csv').open(mode) as output:
        output.write('step,time_ps,temperature_K,potential_eV,kinetic_eV,volume_A3\n')
        for start in range(0,args.steps,args.chunk):
            simulation.run(min(args.chunk,args.steps-start))
            energy = evaluator.compute(state,simulation.conditions,[POTENTIAL_ENERGY])[POTENTIAL_ENERGY]
            values = (simulation.step_count,simulation.time,float(simulation.conditions.get_temperature(state)),
                      float(energy),float(state.kinetic_energy),float(state.volume))
            output.write(','.join(map(str,values))+'\n'); output.flush()
            print('step=%d time=%.6f ps T=%.3f K Epot=%.8f eV Ekin=%.8f eV V=%.6f A^3'%values,flush=True)
            cp.cuda.Stream.null.synchronize()
            if start+args.chunk<args.steps:
                time.sleep(args.pause)
    write(args.outdir/'final.xyz',state.to_atoms(),write_results=False)
    simulation.finalize()


if __name__=='__main__':
    main()
