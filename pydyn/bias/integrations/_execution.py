"""Sampling-owned bindings for core prepared and resident execution."""
import hashlib
import io
import cupy as cp
import torch
from ...dynamics._execution import function, trusted_evaluator
from ...dynamics._execution_adapters import PhysicalBinding, register, register_provider
from ...forces.evaluator import ForceEvaluator, _EXECUTION_ORIGINALS as _EVALUATOR_ORIGINALS
from ...forces.composite import LinearCombinationForceModel, _EXECUTION_ORIGINALS as _COMPOSITION_ORIGINALS
from .pydyn import PyGASForceModel, BiasedForceEvaluator, _RESIDENT_ORIGINALS, _LEGACY_EVALUATOR_ORIGINALS, _RoutedForceModel, _ROUTED_ORIGINALS, _BIAS_SIGNATURE_METHODS
from ._geometry import geometry_matches

_EVALUATOR_COMPUTE = BiasedForceEvaluator.compute


def trusted_bias(bias):
    return type(bias) is PyGASForceModel and all(
        function(getattr(bias, name)) is original
        for name, original in _RESIDENT_ORIGINALS.items())


def trusted_biased_evaluator(evaluator):
    return (all(function(getattr(evaluator, name)) is original
                for name, original in _LEGACY_EVALUATOR_ORIGINALS.items())
            and _trusted_legacy_composition(evaluator)
            and trusted_bias(evaluator.bias) and trusted_evaluator(evaluator.base))


def _trusted_legacy_composition(evaluator):
    model = evaluator.registry.default_model
    if (type(model) is not LinearCombinationForceModel
            or tuple(model.components) != ('physical', 'bias')
            or model.components['bias'] is not evaluator.bias
            or any(weight != 1.0 for weight in model.weights.values())
            or any(evaluator.registry.model_for(prop) is not model
                   for prop in evaluator.bias.implemented_properties)):
        return False
    physical = model.components['physical']
    return (type(physical) is _RoutedForceModel and physical.evaluator is evaluator.base
            and set(physical.implemented_properties) == set(evaluator.bias.implemented_properties)
            and all(function(getattr(model, name)) is original
                    for name, original in _COMPOSITION_ORIGINALS.items())
            and all(function(getattr(physical, name)) is original
                    for name, original in _ROUTED_ORIGINALS.items()))


def _provider_structure(provider):
    key = (id(provider), id(function(provider.compute)))
    if type(provider) is _RoutedForceModel:
        key += (id(provider.evaluator),
                tuple(id(function(getattr(provider, name))) for name in _ROUTED_ORIGINALS))
    return key


def _composition_parts(model):
    if type(model) is not LinearCombinationForceModel or len(model.components) != 2:
        return None
    from ...forces.nep_force import NEPForceModel
    biases = [item for item in model.components.values() if type(item) is PyGASForceModel]
    physical = [item for item in model.components.values() if type(item) is NEPForceModel]
    if len(biases) != 1 or len(physical) != 1 or any(weight != 1.0 for weight in model.weights.values()):
        return None
    return physical[0], biases[0]


def _composition_key(model):
    biases = [item for item in model.components.values() if isinstance(item, PyGASForceModel)]
    if not biases:
        return None
    return (tuple((name, _provider_structure(provider))
                  for name, provider in model.components.items()), tuple(model.weights.items()),
            model.retain_component_energy,
            tuple(id(function(getattr(model, name))) for name in _COMPOSITION_ORIGINALS),
            tuple((id(bias), bias.runtime.fingerprint, bias.runtime.config,
                   id(bias.runtime.runner.model),
                   tuple(id(function(getattr(bias, name))) for name in _BIAS_SIGNATURE_METHODS))
                  for bias in biases))


def _trusted_composition(model):
    parts = _composition_parts(model)
    return (parts is not None and trusted_bias(parts[1])
            and trusted_evaluator(ForceEvaluator.from_model(parts[0]))
            and all(function(getattr(model, name)) is original
                    for name, original in _COMPOSITION_ORIGINALS.items()))


class SamplingBinding(PhysicalBinding):
    implementation = 'Original pyGAS TorchScript forward/backward (dynamic pairs)'

    def __init__(self, evaluator, provider=None):
        self.evaluator = evaluator
        self.composition = evaluator.registry.default_model if provider is None else provider
        if provider is None:
            base, bias = evaluator.base, evaluator.bias
        else:
            physical, bias = _composition_parts(provider)
            base = ForceEvaluator.from_model(physical)
        super().__init__(base)
        self.bias = bias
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
        return (tuple(id(function(getattr(self.bias, name))) for name in _BIAS_SIGNATURE_METHODS),
                runtime.fingerprint, id(runtime.runner.model), runtime.config,
                _composition_key(self.composition))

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
            self.bias._packet_step = execution.program.committed_step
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
         binding=SamplingBinding, hook_type=PyGASForceModel, trusted_hook=trusted_bias)


register_provider(LinearCombinationForceModel, trusted=_trusted_composition,
                  binding=SamplingBinding, key=_composition_key)
