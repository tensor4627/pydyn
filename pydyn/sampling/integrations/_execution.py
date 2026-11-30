"""Sampling-owned bindings for core prepared and resident execution."""
import hashlib
import io
import cupy as cp
import torch
from ...dynamics._execution import function, trusted_evaluator
from ...dynamics._execution_adapters import PhysicalBinding, register
from ...forces.evaluator import ForceEvaluator, _EXECUTION_ORIGINALS
from .pydyn import PyGASForceModel, BiasedForceEvaluator, _RESIDENT_ORIGINALS
from ._geometry import geometry_matches

_EVALUATOR_COMPUTE = BiasedForceEvaluator.compute


def trusted_bias(bias):
    return type(bias) is PyGASForceModel and all(
        function(getattr(bias, name)) is original
        for name, original in _RESIDENT_ORIGINALS.items())


def trusted_biased_evaluator(evaluator):
    return (function(evaluator.compute) is _EVALUATOR_COMPUTE
            and trusted_bias(evaluator.bias) and trusted_evaluator(evaluator.base))


def parallel_sampling_binding(evaluator):
    """Declare the physical route and trajectory-owned bias for lockstep execution."""
    base, bias = evaluator.base, evaluator.bias
    if (function(evaluator.compute) is not _EVALUATOR_COMPUTE or not trusted_bias(bias)
            or type(base) is not ForceEvaluator or any(
                function(getattr(base, name)) is not original
                for name, original in _EXECUTION_ORIGINALS.items())):
        raise TypeError('Overridden sampling evaluator or hook requires ordinary execution')
    return base, bias, bias.runtime


class SamplingBinding(PhysicalBinding):
    implementation = 'Original pyGAS TorchScript forward/backward (dynamic pairs)'

    def __init__(self, evaluator):
        super().__init__(evaluator.base)
        self.bias = evaluator.bias
        self.hooks = [self.bias]

    def unsupported(self, sim):
        runtime = self.bias.runtime
        if sim.state.has_extension('spin'):
            return 'Spin sampling remains outside the supported pyGAS domain'
        if (runtime.config.mode != 'static' or runtime.neighbor_protocol != 'pairs_v1'
                or not isinstance(getattr(runtime.runner, 'model', None), torch.jit.ScriptModule)):
            return 'Native sampling requires a static original pairs_v1 TorchScript artifact'
        return None

    def neighbor_parameters(self, service):
        config = self.bias.runtime.config
        return config.neighbor_rc, config.max_neighbors

    def check_neighbor_service(self, service):
        from ...neighbors.shared import NeighborView
        return type(self.bias.neighbor_list) is NeighborView and self.bias.neighbor_list.service is service

    @property
    def artifact(self):
        artifact = io.BytesIO()
        torch.jit.save(self.bias.runtime.runner.model, artifact)
        return artifact.getvalue()

    @property
    def history(self):
        return self.bias.runtime.state

    @property
    def cv_size(self):
        return self.bias.runtime.config.cv_size

    @property
    def log_interval(self):
        runtime = self.bias.runtime
        return runtime.config.log_interval if runtime.log_dir is not None else None

    def key(self):
        runtime = self.bias.runtime
        return (tuple(id(function(getattr(self.bias, name))) for name in _RESIDENT_ORIGINALS),
                runtime.fingerprint, id(runtime.runner.model), runtime.config)

    def model_signature(self):
        return hashlib.sha256(self.artifact).digest()

    def validate(self, execution):
        if not trusted_bias(self.bias):
            raise RuntimeError('Sampling methods changed; call prepare() again')
        if self.bias.runtime.last_step != execution.sim.step_count:
            raise RuntimeError('Native MD and sampling clocks diverged')

    def record_calls(self, delta):
        self.bias.runtime.model_calls += delta

    def publish(self, execution):
        with torch.cuda.stream(torch.cuda.default_stream()):
            values = execution.program.values()
            self.bias.runtime._validate_values(values)
            self.bias.runtime.current = {k: v.clone() for k, v in values.items()}
            self.bias.runtime.last_step = execution.program.committed_step
            self.bias.runtime.revision = execution.program.committed_step + 1
            self.bias._set_results(values)
        self.bias._remember_geometry(execution.sim.state)
        self.bias._active, self.bias._dirty, self.bias._pending = False, False, None

    def publish_boundary(self, execution):
        # Static models refresh geometry without advancing a commit clock.
        if geometry_matches(execution.sim.state, self.bias._geometry):
            return
        execution.validate()
        origin = cp.cuda.get_current_stream()
        cp.cuda.Stream.null.wait_event(origin.record())
        try:
            execution.program.refresh(execution.sim.step_count, execution.sim.time)
        finally:
            origin.wait_event(cp.cuda.Stream.null.record())
            delta = execution.program.force_calls - execution.last_calls
            execution.physical.evaluation_count += delta
            self.record_calls(delta)
            execution.last_calls = execution.program.force_calls
        execution._publish()

    def write_logs(self):
        runtime = self.bias.runtime
        runtime._write_logs(runtime.current)


register(BiasedForceEvaluator, trusted=trusted_biased_evaluator,
         binding=SamplingBinding, hook_type=PyGASForceModel, trusted_hook=trusted_bias,
         parallel=parallel_sampling_binding)
