"""Paired, fresh-process NEP + sampling short runs; use a GPU compute node.

Run as python -m tools.benchmark_sampling_pairs --help. Timings are wall times,
not claims of kernel-only CUDA duration. Scientific inputs are explicit.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import wraps
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


class WallProbe:
    """Nested inclusive/exclusive wall accounting with explicit GPU boundaries."""
    def __init__(self, synchronize=lambda: None, clock=time.perf_counter):
        self.synchronize = synchronize
        self.clock = clock
        self.stack = []
        self.rows = defaultdict(lambda: {'calls': 0, 'inclusive_s': 0., 'exclusive_s': 0.})

    def wrap(self, name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            self.synchronize()
            start = self.clock()
            frame = [0.]
            self.stack.append(frame)
            try:
                return function(*args, **kwargs)
            finally:
                self.synchronize()
                elapsed = self.clock() - start
                self.stack.pop()
                row = self.rows[name]
                row['calls'] += 1
                row['inclusive_s'] += elapsed
                row['exclusive_s'] += elapsed - frame[0]
                if self.stack:
                    self.stack[-1][0] += elapsed
        return measured

    @contextmanager
    def patch(self, targets):
        originals = []
        try:
            for obj, attr, name in targets:
                value = getattr(obj, attr)
                if value is None:
                    continue
                own = attr in vars(obj)
                originals.append((obj, attr, value, own))
                setattr(obj, attr, self.wrap(name, value))
            yield
        finally:
            for obj, attr, value, own in reversed(originals):
                if own:
                    setattr(obj, attr, value)
                else:
                    delattr(obj, attr)


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(handle.read()).hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    structures = p.add_mutually_exclusive_group(required=True)
    structures.add_argument('--structure', type=Path)
    structures.add_argument('--gan-repeat', type=int, help='Engineering zincblende GaN fixture, a=4.5 A')
    for name in ('model', 'library', 'sampling-config'):
        p.add_argument('--' + name, type=Path, required=True)
    cv = p.add_mutually_exclusive_group(required=True)
    cv.add_argument('--cv-model', type=Path, help='Saved .pt/.pt2/bundle manifest')
    cv.add_argument('--umbrella', nargs=2, type=float, metavar=('CENTER_A', 'STIFFNESS_EV_A2'))
    p.add_argument('--output', type=Path, default=Path('benchmarks/sampling_pairs_run'))
    p.add_argument('--ensemble', choices=('nve', 'nvt', 'npt'), default='npt')
    for name in ('temperature', 'dt'):
        p.add_argument('--' + name, type=float, required=True, help='K' if name == 'temperature' else 'ps')
    p.add_argument('--t-tau', type=float, default=.1, help='ps')
    p.add_argument('--p-tau', type=float, default=1., help='ps')
    p.add_argument('--pressure', type=float, default=0., help='TargetStress pressure, GPa')
    p.add_argument('--skin', type=float, default=.3)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--seed', type=int, default=431)
    p.add_argument('--write-logs', action='store_true', help='Sampling logs at config.log_interval; default no output')
    p.add_argument('--comparison', choices=('pairs', 'geometry'), default='pairs',
                   help='pairs: ae2ad15 filtered vs candidate; geometry: 512adb8 separate vs fused lifecycle guard, both candidate pairs')
    p.add_argument('--worker', choices=('candidate', 'filtered', 'separate', 'fused'), help=argparse.SUPPRESS)
    p.add_argument('--diagnostic', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--result', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if min(a.steps, a.repeats) < 1 or a.warmup < 0 or (a.gan_repeat is not None and a.gan_repeat < 2):
        p.error('steps/repeats must be positive, warmup nonnegative, GaN repeat >= 2')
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
    import cupy as cp
    import numpy as np
    import torch
    from ase.build import bulk
    from ase.io import read
    from pydyn import State, SimulationContext, TargetStress
    from pydyn.constants import Constants
    from pydyn.dynamics import Simulation, VelocityVerlet, MTTKNPT
    from pydyn.dynamics.ensembles.nvt import NVTNoseHoover
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from pydyn.forces import NEPForceModel, ForceEvaluator, LinearCombinationForceModel
    from pydyn.forces.cache import InputSnapshot
    from pydyn.neighbors import SharedNeighborList
    from pydyn.neighbors.shared import NeighborView
    from pydyn.neighbors.cuda_neighbor import CudaNeighborList
    from pygas.pydyn import PyGASForceModel
    from pygas.runtime import SamplingConfig
    from tools._sampling_pairs_reference import pair_path
    from tools._sampling_geometry_reference import geometry_path
    atoms = read(a.structure) if a.structure else bulk('GaN', 'zincblende', a=4.5, cubic=True).repeat(a.gan_repeat)
    rng = np.random.default_rng(a.seed)
    if a.structure is None:
        atoms.positions += rng.normal(0, .01, atoms.positions.shape)
    state = State().from_atoms(atoms)
    momenta = rng.normal(size=(len(atoms), 3)) * np.sqrt(atoms.get_masses()[:, None] * Constants.kB * a.temperature / Constants.mv2_to_e)
    # Fixed deterministic initialization for both paths; no claim of exact target temperature.
    momenta -= atoms.get_masses()[:, None] * (momenta.sum(axis=0) / atoms.get_masses().sum())
    state.p = cp.asarray(momenta)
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
    evaluator = ForceEvaluator.from_model(LinearCombinationForceModel({"physical": physical, "bias": bias}))
    ensemble = (VelocityVerlet(evaluator) if a.ensemble == 'nve' else
                NVTNoseHoover(a.t_tau, evaluator) if a.ensemble == 'nvt' else
                MTTKNPT(a.t_tau, BarostatConfig.iso(a.p_tau), evaluator))
    context = SimulationContext(target_temp=a.temperature, constraints=[],
        target_stress=TargetStress.constant(dict.fromkeys(('x', 'y', 'z'), a.pressure), unit='GPa') if a.ensemble == 'npt' else None)
    sim = Simulation(state, context, a.dt, [], ensemble, hooks=[bias])
    synchronize = cp.cuda.runtime.deviceSynchronize
    memory = {'device_peak_observed_bytes': 0, 'cupy_pool_peak_observed_used_bytes': 0}
    def diagnostic_boundary():
        synchronize()
        free, total = cp.cuda.runtime.memGetInfo()
        memory['device_peak_observed_bytes'] = max(memory['device_peak_observed_bytes'], total - free)
        memory['cupy_pool_peak_observed_used_bytes'] = max(
            memory['cupy_pool_peak_observed_used_bytes'], cp.get_default_memory_pool().used_bytes())
    probe = WallProbe(diagnostic_boundary)
    with pair_path(a.worker if a.comparison == 'pairs' else 'candidate'), \
            (geometry_path(a.worker) if a.comparison == 'geometry' else nullcontext()):
        sim.initialize()
        sim.run(a.warmup)
        synchronize()
        before_calls, before_builds = physical.evaluation_count, service.rebuild_count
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
        ]
        durations = []
        if a.diagnostic:
            with probe.patch(targets):
                start = time.perf_counter()
                for _ in range(a.steps):
                    synchronize(); step_start = time.perf_counter()
                    sim.step()
                    synchronize(); durations.append(time.perf_counter() - step_start)
                elapsed = time.perf_counter() - start
        else:
            # No per-step probes, dispatch wrappers, or extra synchronization.
            start = time.perf_counter()
            for _ in range(a.steps):
                sim.step()
            synchronize()
            elapsed = time.perf_counter() - start
        result = {
            'path': a.worker, 'comparison': a.comparison, 'diagnostic': a.diagnostic, 'ms_per_step': elapsed * 1000 / a.steps,
            'steps': a.steps, 'warmup': a.warmup, 'atoms': len(atoms),
            'evaluations': physical.evaluation_count - before_calls,
            'rebuilds': service.rebuild_count - before_builds,
            'candidate_edges_final': service._master.candidate_edge_count,
            'sampling_edges_final': service._pairs[bias.neighbor_request()].shape[0],
            'cupy_pool_reserved_bytes_end': cp.get_default_memory_pool().total_bytes(),
            'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'diagnostic_memory': memory if a.diagnostic else None,
            'memory_note': 'Diagnostic device peak is sampled at probe boundaries and includes other processes, not an exact allocation peak. Separate allocators: CuPy retained pool at end includes warmup; Torch peak includes live warmup state. Native NEP allocations excluded; do not sum as total GPU peak.',
            'sampling_config': raw, 'nep_cutoff': physical.neighbor_cutoff,
            'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cupy': cp.__version__,
            'sampling_fingerprint': bias.runtime.fingerprint,
            'diagnostic_step_p95_ms': float(np.percentile(durations, 95)) * 1000 if durations else None,
            'probes': dict(probe.rows),
        }
        if a.diagnostic:
            candidates = probe.rows['native_candidates']['calls']
            fallback = probe.rows['native_filtered_csr']['calls']
            result['dispatch_verified'] = candidates == result['evaluations'] and candidates > 0 and fallback == 0
            if not result['dispatch_verified']:
                raise RuntimeError(f'Candidate CSR not active: candidates={candidates}, fallback={fallback}, evaluations={result["evaluations"]}')
        sim.finalize()
    a.result.write_text(json.dumps(result, indent=2) + '\n')


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        worker(args)
        return
    import pygas

    pygas_root = Path(pygas.__file__).resolve().parent
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    paths = [args.model, args.library, args.sampling_config]
    paths += [p for p in (args.structure, args.cv_model) if p is not None]
    paths += [Path(__file__), Path(__file__).with_name('_sampling_pairs_reference.py'),
              Path(__file__).with_name('_sampling_geometry_reference.py')]
    paths += sorted(pygas_root.rglob('*.py'))
    repo = Path(__file__).resolve().parents[1]
    metadata = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'pygas_package_root': str(pygas_root),
        'sha256': {str(p): digest(p) for p in paths},
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        'working_diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=repo)).hexdigest(),
        'git_status': subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True),
        'scope': 'Fresh independent trajectories. Engineering fixture is not the historical 5090 production workload.',
        'timing': 'Unprobed block wall time is acceptance metric. Diagnostic p95 and nested inclusive/exclusive wall times include synchronization/probe overhead; not CUDA kernel times.'}
    try:
        metadata['gpu_background_before'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,utilization.gpu,memory.used', '--format=csv'], text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        metadata['gpu_background_before'] = str(error)
    (root / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    base = list(sys.argv[1:] if argv is None else argv)
    rows = []
    baseline, optimized = ('filtered', 'candidate') if args.comparison == 'pairs' else ('separate', 'fused')
    for repeat in range(args.repeats):
        order = (baseline, optimized) if repeat % 2 == 0 else (optimized, baseline)
        for diagnostic in (False, True):
            for path in order:
                name = f'{repeat}-{path}-{"diagnostic" if diagnostic else "steady"}'
                result = root / (name + '.json')
                command = [sys.executable, '-m', 'tools.benchmark_sampling_pairs', *base,
                           '--worker', path, '--result', str(result)]
                if diagnostic:
                    command.append('--diagnostic')
                with (root / (name + '.log')).open('w') as log:
                    subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
                row = json.loads(result.read_text()); row['repeat'] = repeat
                rows.append(row)
                print(name, row['ms_per_step'], 'ms/step', flush=True)
    summary = {}
    for path in (baseline, optimized):
        steady = [r['ms_per_step'] for r in rows if r['path'] == path and not r['diagnostic']]
        diagnostic = [r['ms_per_step'] for r in rows if r['path'] == path and r['diagnostic']]
        pairs = [r['probes']['sampling_pairs']['inclusive_s'] * 1000 / args.steps
                 for r in rows if r['path'] == path and r['diagnostic']]
        summary[path] = {'median_ms': statistics.median(steady), 'min_ms': min(steady), 'max_ms': max(steady),
            'stdev_ms': statistics.stdev(steady) if len(steady) > 1 else 0.,
            'diagnostic_pairs_ms_per_step_median': statistics.median(pairs),
            'diagnostic_geometry_guard_ms_per_step_median': statistics.median([
                r['probes']['sampling_geometry_guard']['inclusive_s'] * 1000 / args.steps
                for r in rows if r['path'] == path and r['diagnostic']]),
            'diagnostic_overhead_percent': 100 * (statistics.median(diagnostic) / statistics.median(steady) - 1)}
    summary[f'paired_{optimized}_minus_{baseline}_ms'] = [
        next(r['ms_per_step'] for r in rows if r['repeat'] == i and r['path'] == optimized and not r['diagnostic']) -
        next(r['ms_per_step'] for r in rows if r['repeat'] == i and r['path'] == baseline and not r['diagnostic'])
        for i in range(args.repeats)]
    (root / 'report.json').write_text(json.dumps({'summary': summary, 'runs': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
