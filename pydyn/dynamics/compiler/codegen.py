"""Generate bounded CUDA regions from typed expressions, independent of ensemble."""
import hashlib
import numpy as np
import cupy as cp
from .ir import PointwiseProgram


def generate_source(programs):
    if not programs or len(programs) > 8 or any(type(p) is not PointwiseProgram for p in programs):
        raise ValueError('A region needs 1..8 pointwise programs')
    # Field names are a fixed alphabet; user labels/source never enter CUDA text.
    lines = []
    counter = 0
    def emit(expr, stage):
        nonlocal counter
        kind, args = expr.kind, expr.args
        if kind == 'constant': return float(args[0]).hex()
        if kind == 'field': return 'v_' + args[0]
        if kind == 'parameter': return f'{args[0]}_{stage}'
        values = [emit(arg, stage) for arg in args]
        intrinsic = {'add': '__dadd_rn', 'sub': '__dsub_rn', 'mul': '__dmul_rn',
                     'div': '__ddiv_rn', 'fma': '__fma_rn', 'exp': 'exp',
                     'expm1': 'expm1', 'sqrt': '__dsqrt_rn'}
        value = '-(' + values[0] + ')' if kind == 'neg' else intrinsic[kind] + '(' + ','.join(values) + ')'
        name = f't{counter}'
        counter += 1
        lines.append(f'    double {name} = {value};')
        return name
    for stage, program in enumerate(programs):
        lines.append(f'    // Original operator {stage}: ordered FP64 statements.')
        for statement in program.statements:
            value = emit(statement.value, stage)
            lines.append(f'    v_{statement.target} = {value};')
    writes = set().union(*(set(p.writes) for p in programs))
    fields = writes | set().union(*(p.reads for p in programs))
    loads = [f'    double v_{name} = {name}[{"i/3" if name == "m" else "i"}];'
             for name in ('r', 'p', 'm', 'force') if name in fields]
    scalars = ', '.join(f'double dt_{i}, double kick_{i}' for i in range(len(programs)))
    body = '\n'.join(loads + lines + [f'    {name}[i] = v_{name};' for name in ('r', 'p') if name in writes])
    return '''extern "C" __global__ void pointwise_region(double* r, double* p,
    const double* m, const double* force, long long n, ''' + scalars + ''') {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3*n) return;
''' + body + '\n}\n'


def supported(state, force=None):
    """Preflight every bound array and reject aliasing before the first write."""
    n = state.N
    arrays = [(state.r, (n, 3)), (state.p, (n, 3)), (state.m, (n,))]
    if force is not None: arrays.append((force, (n, 3)))
    device = cp.cuda.runtime.getDevice()
    if n < 1 or any(type(a) is not cp.ndarray or a.dtype != cp.float64
                    or a.shape != shape or not a.flags.c_contiguous or a.device.id != device
                    for a, shape in arrays):
        return False
    spans = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a, _ in arrays)
    return all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


class CompiledRegion:
    def __init__(self, programs):
        self.programs = tuple(programs)
        self.source = generate_source(self.programs)
        self.digest = hashlib.sha256(self.source.encode()).hexdigest()
        self.kernel = cp.RawKernel(self.source, 'pointwise_region', options=('--std=c++17', '--fmad=false'))
        self.launch_count = 0
        self.device = cp.cuda.runtime.getDevice()
        self.needs_force = any('force' in p.reads for p in self.programs)
        self.kernel.compile()

    def launch(self, state, times, force=None):
        from ...constants import Constants
        if len(times) != len(self.programs):
            raise ValueError('One timestep is required per operator')
        if self.device != cp.cuda.runtime.getDevice() or not supported(state, force):
            raise ValueError('Compiled pointwise regions require nonaliasing contiguous FP64 state')
        if self.needs_force and force is None:
            raise ValueError('The region requires a force packet')
        scalars = tuple(v for dt in times for v in (np.float64(dt), np.float64(dt * Constants.e_to_mv2)))
        self.kernel(((state.N*3 + 127)//128,), (128,),
                    (state.r, state.p, state.m, state.r if force is None else force, np.int64(state.N), *scalars))
        self.launch_count += 1

    def warmup(self):
        from types import SimpleNamespace
        dummy = SimpleNamespace(N=2, r=cp.ones((2,3)), p=cp.ones((2,3)), m=cp.ones(2))
        self.launch(dummy, [0.001] * len(self.programs), cp.ones((2,3)) if self.needs_force else None)
        cp.cuda.get_current_stream().synchronize()
        self.launch_count = 0
