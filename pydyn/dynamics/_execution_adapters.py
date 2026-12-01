"""Exact-class optional execution integrations, registered by their owner.

Core execution never imports optional integrations to probe their availability.
Registrations are immutable and are part of each prepared plan's signature.
"""
_evaluators = {}
_hooks = {}


def register(evaluator_type, *, trusted, binding, hook_type, trusted_hook, parallel=None):
    entries = ((_evaluators, evaluator_type, (trusted, binding, parallel)),
               (_hooks, hook_type, trusted_hook))
    for registry, cls, value in entries:
        if cls in registry and registry[cls] != value:
            raise ValueError('Execution adapter registration is immutable')
    for registry, cls, value in entries:
        registry[cls] = value


def evaluator_adapter(evaluator):
    return _evaluators.get(type(evaluator))


def parallel_binding(evaluator):
    adapter = evaluator_adapter(evaluator)
    return None if adapter is None or adapter[2] is None else adapter[2](evaluator)


def hook_is_trusted(hook):
    check = _hooks.get(type(hook))
    return check is not None and check(hook)


def signature():
    return tuple(_evaluators.items()), tuple(_hooks.items())


class PhysicalBinding:
    """Resident physical force execution with no optional model or history."""
    implementation = 'Physical NEP'
    artifact = b''
    history = None
    log_interval = None
    readback_boundaries = ()

    def __init__(self, evaluator):
        self.base = evaluator
        self.hooks = []

    def unsupported(self, sim):
        return None

    def neighbor_parameters(self, service):
        return service.cutoff, 1

    def check_neighbor_service(self, service):
        return True

    def native_spec(self, state):
        """Return the optional native force addend's tensor contract."""
        return {}

    def key(self):
        return None

    def model_signature(self):
        return None

    def validate(self, execution):
        pass

    def record_calls(self, delta):
        pass

    def publish(self, execution):
        pass

    def publish_boundary(self, execution):
        pass

    def write_logs(self):
        pass


def resident_binding(evaluator):
    from ..forces.evaluator import ForceEvaluator
    if type(evaluator) is ForceEvaluator:
        return PhysicalBinding(evaluator)
    adapter = evaluator_adapter(evaluator)
    return None if adapter is None or not adapter[0](evaluator) else adapter[1](evaluator)
