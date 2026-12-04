"""One fresh-process atomic MD + sampling benchmark; use a GPU compute node.

Alternate generic/cupy/affine/native/device in five independent runs per route.

Run as python -m tools.benchmark_native_execution --help. Timings are wall times,
not claims of kernel-only CUDA duration. Scientific inputs are explicit.
"""
import argparse
import json
from pathlib import Path
import time

from tools.benchmark_sampling_pairs import WallProbe, digest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure', type=Path, required=True, help='Extended XYZ with mass and vel (A/fs) arrays')
    for name in ('model', 'library', 'sampling-config'):
        p.add_argument('--' + name, type=Path, required=True)
    cv = p.add_mutually_exclusive_group(required=True)
    cv.add_argument('--cv-model', type=Path, help='Saved .pt/.pt2/bundle manifest')
    cv.add_argument('--umbrella', nargs=2, type=float, metavar=('CENTER_A', 'STIFFNESS_EV_A2'))
    p.add_argument('--output', type=Path, default=Path('benchmarks/native_execution_run'))
    p.add_argument('--ensemble', choices=('npt','nve','nhc','berendsen'), default='npt')
    for name in ('temperature', 'dt'):
        p.add_argument('--' + name, type=float, required=True, help='K' if name == 'temperature' else 'ps')
    p.add_argument('--t-tau', type=float, default=.1, help='ps')
    p.add_argument('--p-tau', type=float, default=1., help='ps')
    p.add_argument('--pressure', type=float, default=0., help='TargetStress pressure, GPa')
    p.add_argument('--skin', type=float, default=.3)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--write-logs', action='store_true', help='Sampling logs at config.log_interval; default no output')
    p.add_argument('--composition', choices=('canonical', 'legacy'), default='canonical',
                   help='Ordinary named force composition, or the compatible constructor')
    p.add_argument('--execution', choices=('generic','cupy','affine','native','device'), default='native')
    p.add_argument('--stepwise', action='store_true', help='Time repeated public step() entries')
    p.add_argument('--observer-interval', type=int, default=0, help='Built-in scalar history callback frequency; zero disables')
    p.add_argument('--profile', action='store_true', help='Separate Python call census; never use this timing for acceptance')
    p.add_argument('--diagnostic', action='store_true', help='Synchronized inclusive/exclusive diagnostics, separate from throughput')
    p.add_argument('--result', type=Path, help='Output JSON; default OUTPUT/result.json')
    a = p.parse_args(argv)
    if a.steps < 1 or a.warmup < 0:
        p.error('steps must be positive and warmup nonnegative')
    if a.profile and a.diagnostic:
        p.error('profile and diagnostic measurements must be separate')
    import math
    for key in ('temperature', 'dt', 't_tau', 'p_tau', 'skin'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f'{key} must be finite and positive')
    if not math.isfinite(a.pressure):
        p.error('pressure must be finite')
    for key in ('structure', 'model', 'library', 'cv_model', 'sampling_config'):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve(strict=True))
    if a.umbrella and (not all(math.isfinite(x) for x in a.umbrella) or a.umbrella[1] < 0):
        p.error('umbrella parameters must be finite and stiffness nonnegative')
    return a


def worker(a):
    import pydyn
    assert Path(pydyn.__file__).resolve().parent == Path.cwd()/"pydyn"
    import cupy as cp
    import numpy as np
    import torch
    from ase.io import read
    from pydyn import State, SimulationContext, TargetStress
    from pydyn.dynamics import Simulation, MTTKNPT
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from pydyn.forces import NEPForceModel, ForceEvaluator, LinearCombinationForceModel
    from pydyn.forces.cache import InputSnapshot
    from pydyn.neighbors import SharedNeighborList
    from pydyn.neighbors.shared import NeighborView
    from pydyn.neighbors.cuda_neighbor import CudaNeighborList
    from pydyn.bias import SamplingConfig, PyGASForceModel, BiasedForceEvaluator
    atoms = read(a.structure)
    # Match GPUMD extended XYZ units and the supplied initial conditions.
    if 'vel' not in atoms.arrays or 'mass' not in atoms.arrays:
        raise ValueError('Structure requires mass and vel (A/fs) arrays')
    atoms.set_masses(atoms.arrays['mass'])
    state = State().from_atoms(atoms)
    velocities_ps = np.asarray(atoms.arrays['vel'], dtype=np.float64) * 1000.0
    assert velocities_ps.shape == (len(atoms), 3) and np.isfinite(velocities_ps).all()
    state.p = cp.asarray(atoms.get_masses()[:, None] * velocities_ps)
    raw = json.loads(a.sampling_config.read_text())
    numbers = tuple(map(int, atoms.numbers))
    if 'atomic_numbers' in raw and tuple(raw['atomic_numbers']) != numbers:
        raise ValueError('SamplingConfig atom order differs from structure')
    raw['atomic_numbers'] = numbers
    config = SamplingConfig(**raw)
    artifact = a.cv_model
    if a.umbrella:
        if config.mode != 'static' or config.cv_size != 1:
            raise ValueError('Built-in umbrella requires static mode and cv_size=1')
        from examples.nep_sampling import MeanDistanceUmbrella
        artifact = MeanDistanceUmbrella(*a.umbrella)
    physical = NEPForceModel(a.model, library=a.library, neighbor_backend='pydyn')
    bias = PyGASForceModel(artifact, config, CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc),
                          log_dir=a.result.parent / (a.result.stem + '-logs') if a.write_logs else None)
    service = SharedNeighborList.bind({'nep': physical, 'sampling': bias}, skin=a.skin)
    evaluator = (ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'bias': bias})) if a.composition == 'canonical' else
        BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias))
    from pydyn.dynamics.ensembles import VelocityVerlet, NVTNoseHoover, NVTBerendsen
    ensemble = (MTTKNPT(a.t_tau, BarostatConfig.iso(a.p_tau), evaluator) if a.ensemble=='npt' else
                VelocityVerlet(evaluator) if a.ensemble=='nve' else
                NVTNoseHoover(a.t_tau,evaluator) if a.ensemble=='nhc' else NVTBerendsen(a.t_tau,evaluator))
    context = SimulationContext(target_temp=a.temperature, constraints=[],
        target_stress=TargetStress.constant(dict.fromkeys(('x', 'y', 'z'), a.pressure), unit='GPa'))
    sim = Simulation(state, context, a.dt, [], ensemble, hooks=[bias])
    if a.observer_interval:
        from pydyn.observers import HistoryRecorder
        sim.observers.append(HistoryRecorder({"time":lambda s:s.time},interval=a.observer_interval))
    synchronize = cp.cuda.runtime.deviceSynchronize
    memory = {'device_peak_observed_bytes': 0, 'cupy_pool_peak_observed_used_bytes': 0}
    # A synchronization-only boundary for both languages; allocator polling is excluded.
    probe = WallProbe(synchronize)
    from pydyn.bias import runtime as sampling_runtime
    try:
        synchronize()
        initialization_start = time.perf_counter()
        sim.initialize()
        synchronize()
        initialization_seconds = time.perf_counter() - initialization_start
        preparation_seconds = 0.
        mode=a.execution
        preparation=None
        if mode != 'generic':
            preparation_start = time.perf_counter()
            from tools._native_execution_reference import native_path
            from tools._native_chains_reference import chain_path
            with native_path(mode in ('affine','native','device')), chain_path(mode in ('native','device')):
                preparation=sim.prepare(backend="device" if mode == "device" else "auto")
            synchronize()
            preparation_seconds = time.perf_counter() - preparation_start
            if mode == 'device' and preparation['backend'] != 'device':
                raise RuntimeError('Requested device graphs unavailable: '+str(preparation))
            selected=any('Native CUDA' in item for item in preparation['optimized'])
            if a.ensemble=='npt' and selected != (mode in ('affine','native','device')):
                raise RuntimeError('Requested execution route unavailable: '+str(preparation))
        warmup_start = time.perf_counter()
        sim.run(a.warmup)
        synchronize()
        warmup_seconds = time.perf_counter() - warmup_start
        native_executor=getattr(sim._execution_plan,'native_executor',None)
        chain_executors=getattr(sim._execution_plan,'chain_executors',())
        before_chains=sum(e.call_count for e in chain_executors)
        before_launches=native_executor.launch_count if native_executor is not None else 0
        resident=getattr(sim._execution_plan,'resident_execution',None)
        neighbors=resident.neighbors if resident is not None else service
        before_calls, before_builds = physical.evaluation_count, neighbors.rebuild_count
        before_native_steps=resident.program.step_count if resident is not None else 0
        before_instructions=getattr(resident.program,"instruction_dispatches",0) if resident is not None else 0
        if resident is not None:
            import os
            resident.program.trace(bool(os.getenv("PYDYN_CUDA_TRACE")))
        if resident is not None and a.diagnostic:
            resident.program.diagnostics(True)
        torch.cuda.reset_peak_memory_stats()
        targets = [
            (physical, '_candidates', 'native_candidates'), (physical, '_external', 'native_filtered_csr'),
            (physical, '_evaluate', 'nep_evaluate'),
            (SharedNeighborList, '_prepare', 'neighbors_prepare'),
            (SharedNeighborList, '_find', 'neighbors_filtered_view'),
            (NeighborView, 'find_minimum_pairs', 'sampling_pairs'),
            (InputSnapshot, 'matches', 'snapshot_compare'), (InputSnapshot, '__init__', 'snapshot_copy'),
            (bias, '_assert_geometry', 'sampling_geometry_guard'),
            (bias, '_remember_geometry', 'sampling_geometry_copy'),
            (bias, '_inputs', 'sampling_inputs'), (bias.runtime, 'evaluate', 'sampling_evaluate'),
            (bias.runtime, '_evaluate_prevalidated', 'sampling_evaluate_checked'),
            (bias.runtime, 'commit', 'history_commit'),
            (type(bias.runtime.runner), '__call__', 'model'),
            (sampling_runtime, '_clone', 'bias_clone'),
            (bias.runtime, '_validate_values', 'bias_validate'),
            (bias, '_set_results', 'bias_set_results'),
            (bias, '_evaluate', 'bias_evaluate_bridge'),
            (bias, 'compute', 'bias_compute'),
            (BiasedForceEvaluator, 'compute', 'bias_addition'),
            (ForceEvaluator, '_compute', 'force_routing'),
            (sim, 'step', 'step'),
        ]
        targets.append((sim._execution_plan if sim._execution_plan else ensemble,
                        'execute' if sim._execution_plan else 'step', 'integrator'))
        durations = []
        profiling=a.profile
        python_profile=None
        if profiling:
            import cProfile
            profiler=cProfile.Profile()
            profiler.enable();start=time.perf_counter()
            sim.run(a.steps)
            synchronize();elapsed=time.perf_counter()-start;profiler.disable()
            python_profile=[{'file':e.code.co_filename,'name':e.code.co_name,'calls':e.callcount}
                            for e in profiler.getstats() if not isinstance(e.code,str)]
        elif a.diagnostic and resident is not None:
            start=time.perf_counter()
            for _ in range(a.steps):
                synchronize();step_start=time.perf_counter();sim.step();synchronize()
                durations.append(time.perf_counter()-step_start)
            elapsed=time.perf_counter()-start
        elif a.diagnostic:
            with probe.patch(targets):
                if sim._execution_plan is not None:
                    # Instrumentation intentionally wraps provider compute. This
                    # diagnostic-only signature is established after installing probes.
                    import importlib
                    signature=importlib.import_module(type(sim._execution_plan).__module__).signature
                    sim._execution_plan.expected=signature(sim)
                    sim._execution_plan.validate()
                sim._prepared_run_depth += 1
                start = time.perf_counter()
                for _ in range(a.steps):
                    synchronize(); step_start = time.perf_counter()
                    sim.step()
                    synchronize(); durations.append(time.perf_counter() - step_start)
                elapsed = time.perf_counter() - start
                sim._prepared_run_depth -= 1
        else:
            # No per-step probes, dispatch wrappers, or extra synchronization.
            start = time.perf_counter()
            if a.stepwise:
                for _ in range(a.steps):
                    sim.step()
            else:
                sim.run(a.steps)
            synchronize()
            elapsed = time.perf_counter() - start
        result = {
            'composition': a.composition,
            'initialization_seconds': initialization_seconds,
            'preparation_seconds': preparation_seconds,
            'warmup_seconds': warmup_seconds,
            'steady_seconds': elapsed,
            'native_chain_calls':sum(e.call_count for e in chain_executors)-before_chains,
            'native_launches':native_executor.launch_count-before_launches if native_executor is not None else 0,
            'python_profile':python_profile, 'ensemble':a.ensemble, 'execution':mode, 'preparation':preparation, 'path': 'candidate', 'diagnostic': a.diagnostic, 'ms_per_step': elapsed * 1000 / a.steps,
            'steps': a.steps, 'warmup': a.warmup, 'atoms': len(atoms),
            'stepwise':a.stepwise, 'observer_interval':a.observer_interval,
            'evaluations': physical.evaluation_count - before_calls,
            'rebuilds': neighbors.rebuild_count - before_builds,
            'candidate_edges_final': (resident.neighbors.candidates()[1].numel() if resident is not None else service._master.candidate_edge_count),
            'sampling_edges_final': (resident.neighbors.packet()[2].item() if resident is not None else
                                     int(bias.neighbor_list.find_masked_pairs(state)[2]) if bias.runtime.neighbor_protocol=='masked_pairs_v1' else service._pairs[bias.neighbor_request()].shape[0]),
            'native_completed_steps': (resident.program.step_count-before_native_steps if resident is not None else 0),
            "native_instruction_dispatches": (getattr(resident.program,"instruction_dispatches",0)-before_instructions if resident is not None else 0),
            'native_diagnostic_ms': (resident.program.diagnostic_times() if resident is not None and a.diagnostic else None),
            'cupy_pool_reserved_bytes_end': cp.get_default_memory_pool().total_bytes(),
            'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'diagnostic_memory': memory if a.diagnostic else None,
            'memory_note': 'Diagnostic peak polling disabled; zero fields are not measured peaks. CuPy retained pool includes warmup; Torch allocated peak includes live initial state. Excludes native NEP allocations; do not sum as total GPU peak.',
            'sampling_config': raw, 'nep_cutoff': float(physical.neighbor_cutoff),
            'device': torch.cuda.get_device_name(),
            'device_uuid': str(torch.cuda.get_device_properties(0).uuid), 'torch': torch.__version__, 'cupy': cp.__version__,
            'sampling_fingerprint': bias.runtime.fingerprint,
            'diagnostic_step_p95_ms': float(np.percentile(durations, 95)) * 1000 if durations else None,
            'probes': dict(probe.rows),
        }
        if a.ensemble=='npt' and resident is None and mode in ('native','device') and result['native_chain_calls'] != 4*a.steps:
            raise RuntimeError('Native chain executor unavailable or fell back')
        if a.ensemble=='npt' and resident is None and mode in ('affine','native','device') and result['native_launches'] != 3*a.steps:
            raise RuntimeError('Native executor unexpectedly fell back: '+str(result['native_launches']))
        if resident is not None:
            result["dispatch_verified"]=result["evaluations"]==a.steps and result["native_completed_steps"]==a.steps
            if not result["dispatch_verified"]:
                raise RuntimeError("Resident candidate execution counter mismatch")
        elif a.diagnostic:
            candidates = probe.rows['native_candidates']['calls']
            fallback = probe.rows['native_filtered_csr']['calls']
            result['dispatch_verified'] = candidates == result['evaluations'] and candidates > 0 and fallback == 0
            if not result['dispatch_verified']:
                raise RuntimeError(f'Candidate CSR not active: candidates={candidates}, fallback={fallback}, evaluations={result["evaluations"]}')
        np.savez(a.result.with_suffix('.state.npz'), r=cp.asnumpy(state.r), p=cp.asnumpy(state.p),
                 box=cp.asnumpy(state.box), **{'bias_'+k:v.detach().cpu().numpy() for k,v in bias.runtime.current.items()})
    finally:
        sim.finalize()
    result['provenance']=provenance(a)
    a.result.write_text(json.dumps(result, indent=2) + '\n')



def provenance(args):
    import subprocess
    import pydyn
    root=Path(pydyn.__file__).resolve().parents[1]
    paths=[getattr(args,name) for name in ('structure','model','library','sampling_config','cv_model')]
    paths += [Path(__file__),root/'tools/benchmark_sampling_pairs.py']
    paths += list((root/'pydyn/dynamics').rglob('*.py'))
    paths += list((root/'pydyn/forces').rglob('*.py'))
    paths += list((root/'pydyn/bias').rglob('*.py'))
    paths += [root/'pydyn/checkpoint.py']
    paths += [root/'tools/_native_chains_reference.py', root/'tools/_native_execution_reference.py']
    paths += list((root/'pydyn/dynamics/native').glob('*'))
    paths += list((root/'pydyn/dynamics').glob('*.so'))
    paths += list((root/'pydyn/neighbors').glob('*.so'))
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        dirty=subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True)
    except (OSError,subprocess.CalledProcessError):
        commit=dirty=None
    return {'commit':commit,'working_tree':dirty,'package_root':str(root/'pydyn'),
            'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'sha256':{str(p):digest(p) for p in paths if p is not None and p.is_file()}}


def main(argv=None):
    a=parse_args(argv)
    if a.result is None:
        a.output.mkdir(parents=True,exist_ok=True)
        a.result=a.output/'result.json'
    a.result.parent.mkdir(parents=True,exist_ok=True)
    worker(a)


if __name__ == '__main__':
    main()
