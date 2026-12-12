"""Paired, fresh-process complete-MD benchmarks of independent/batched NEP.

Supply real inputs; write reports under ignored benchmarks/ or workspace/.
This measures engineering throughput, not sampling convergence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def run(a):
    import cupy as cp
    import pydyn
    from ase.io import read
    from pydyn import State, SimulationContext
    from pydyn.dynamics import Simulation, ParallelSimulation, VelocityVerlet, MaxwellBoltzmannDistribution
    from pydyn.forces import NEPBatch, NEPForceModel, ForceEvaluator
    from pydyn.neighbors import SharedNeighborList

    root = Path(__file__).resolve().parents[1]
    if Path(pydyn.__file__).resolve().parent != root / 'pydyn':
        raise RuntimeError('Imported a different PyDyn checkout')
    atoms = read(a.structure)
    states = [State().from_atoms(atoms.copy()) for _ in range(a.replicas)]
    contexts = [SimulationContext(target_temp=a.temperature, constraints=[]) for _ in states]
    for index, (state, context) in enumerate(zip(states, contexts)):
        cp.random.seed(a.seed + index)
        MaxwellBoltzmannDistribution().initialize(state, context.resolve(step=0, time=0.))
    start = time.perf_counter()
    batch = NEPBatch(a.model, states, library=a.library) if a.route == 'parallel' else None
    physical = batch.models if batch else [NEPForceModel(a.model, library=a.library,
        neighbor_backend='pydyn') for _ in states]
    if not batch:
        for model in physical:
            SharedNeighborList.bind({'physical': model}, skin=.3)
    sims = [Simulation(state, context, a.dt, [], VelocityVerlet(ForceEvaluator.from_model(model)))
            for state, context, model in zip(states, contexts, physical)]
    preparation_reports = []
    if batch is None and a.serial_backend != 'ordinary':
        preparation_reports = [sim.prepare(backend=a.serial_backend) for sim in sims]
    group = ParallelSimulation(sims, batch) if batch else None
    def advance(steps):
        if group:
            group.run(steps)
        else:
            for sim in sims:
                sim.run(steps)
    advance(a.warmup)
    cp.cuda.runtime.deviceSynchronize()
    preparation = time.perf_counter() - start
    start = time.perf_counter()
    advance(a.steps)
    cp.cuda.runtime.deviceSynchronize()
    elapsed = time.perf_counter() - start
    free, total = cp.cuda.runtime.memGetInfo()
    sources = [a.structure, a.model, a.library, root / 'pydyn/forces/nep_batch.py',
               root / 'pydyn/dynamics/parallel.py', root / 'pydyn/dynamics/driver.py',
               root / 'pydyn/forces/nep_force.py', root / 'pydyn/dynamics/ensembles/base.py',
               root / 'pydyn/forces/native/nep_bridge.cu',
               root / 'pydyn/forces/native/nep_external_neighbors.cuh']
    manifest = a.library.with_suffix('.json')
    if manifest.is_file():
        sources.append(manifest)
    for name in ('pydyn.dynamics._native_device', 'pydyn.dynamics._native_npt'):
        module = sys.modules.get(name)
        if module is not None and getattr(module, '__file__', None):
            sources.append(Path(module.__file__))
    device = cp.cuda.runtime.getDevice()
    gpu_name = cp.cuda.runtime.getDeviceProperties(device)['name']
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    result = {'route': a.route, 'replicas': a.replicas, 'atoms_per_replica': len(atoms),
        'seconds': elapsed, 'prepare_and_warmup_seconds': preparation,
        'aggregate_ns_per_day': a.replicas * a.steps * a.dt * 86.4 / elapsed,
        'device_used_bytes_after_run': total - free,
        'memory_scope': 'Device usage includes other processes; not per-process peak',
        'native_force_calls': batch.evaluation_count if batch else sum(m.evaluation_count for m in physical),
        'batch_backend': batch.backend if batch else None,
        'serial_backend': a.serial_backend, 'preparation_reports': preparation_reports,
        'sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'pydyn_root': str(root), 'python': sys.version, 'cupy': cp.__version__,
        'device_id': device, 'gpu_name': gpu_name,
        'cuda_driver_version': cp.cuda.runtime.driverGetVersion(),
        'cuda_runtime_version': cp.cuda.runtime.runtimeGetVersion(),
        'steps': a.steps, 'warmup': a.warmup, 'temperature_K': a.temperature, 'dt_ps': a.dt,
        'scope': 'NVE full-step timing with explicit serial backend, not NEP-only or scientific convergence'}
    for sim in sims:
        sim.finalize()
    return result


def compare(a):
    pairs = []
    for repeat in range(a.repeats):
        pair = {}
        for route in (('serial', 'parallel') if repeat % 2 == 0 else ('parallel', 'serial')):
            output = a.output.with_name(f'{a.output.stem}-{repeat}-{route}.json')
            command = [sys.executable, '-m', 'tools.benchmark_parallel']
            for name, value in vars(a).items():
                if name not in ('route', 'output'):
                    command.extend(['--' + name.replace('_', '-'), str(value)])
            command.extend(['--route', route, '--output', str(output)])
            subprocess.run(command, check=True)
            pair[route] = json.loads(output.read_text())
        pair['speedup'] = pair['serial']['seconds'] / pair['parallel']['seconds']
        pairs.append(pair)
    serial, parallel = ([p[key]['seconds'] for p in pairs] for key in ('serial', 'parallel'))
    dispersion = max(statistics.pstdev(serial), statistics.pstdev(parallel))
    return {'pairs': pairs, 'median_speedup': statistics.median(p['speedup'] for p in pairs),
        'confirmed': len(pairs) >= 5 and all(p['speedup'] > 1 for p in pairs)
                     and statistics.median(serial) - statistics.median(parallel) > dispersion,
        'scope': 'Alternating fresh-process pairs on one GPU; engineering throughput only'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('structure', 'model', 'library', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--route', choices=('compare', 'serial', 'parallel'), default='compare')
    p.add_argument('--serial-backend', choices=('ordinary', 'auto', 'device'), default='ordinary')
    p.add_argument('--replicas', type=int, default=4)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--temperature', type=float, default=300.)
    p.add_argument('--dt', type=float, default=.001, help='picoseconds')
    p.add_argument('--seed', type=int, default=71)
    a = p.parse_args()
    if min(a.replicas, a.steps, a.repeats) < 1 or a.warmup < 0:
        p.error('replicas, steps and repeats must be positive; warmup nonnegative')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = compare(a) if a.route == 'compare' else run(a)
    a.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
