"""Exact-class optional execution integrations, registered by their owner.

Core execution never imports optional integrations to probe their availability.
Registrations are immutable and are part of each prepared plan's signature.
"""
_evaluators = {}
_hooks = {}
_providers = {}


def register(evaluator_type, *, trusted, binding, hook_type, trusted_hook):
    entries = ((_evaluators, evaluator_type, (trusted, binding)),
               (_hooks, hook_type, trusted_hook))
    for registry, cls, value in entries:
        if cls in registry and registry[cls] != value:
            raise ValueError('Execution adapter registration is immutable')
    for registry, cls, value in entries:
        registry[cls] = value


def register_provider(provider_type, *, trusted, binding, key):
    """Optional packages register exact provider layouts and resident bindings."""
    value = (trusted, binding, key)
    if provider_type in _providers and _providers[provider_type] != value:
        raise ValueError('Execution adapter registration is immutable')
    _providers[provider_type] = value


def provider_adapter(provider):
    return _providers.get(type(provider))


def provider_key(provider):
    adapter = provider_adapter(provider)
    return None if adapter is None else adapter[2](provider)


def has_optional_integration(evaluator):
    if evaluator_adapter(evaluator) is not None:
        return True
    providers = getattr(evaluator, 'providers', None)
    return callable(providers) and any(provider_key(item) is not None for item in providers())


def evaluator_adapter(evaluator):
    return _evaluators.get(type(evaluator))


def hook_is_trusted(hook):
    check = _hooks.get(type(hook))
    return check is not None and check(hook)


def signature():
    return tuple(_evaluators.items()), tuple(_hooks.items()), tuple(_providers.items())


class PhysicalBinding:
    """Resident physical force execution with no optional model or history."""
    implementation = 'Physical NEP'
    artifact = b''
    history = None
    cv_size = 0
    log_interval = None

    def __init__(self, evaluator):
        self.base = evaluator
        self.hooks = []

    def unsupported(self, sim):
        return None

    def neighbor_parameters(self, service):
        return service.cutoff, 1

    def check_neighbor_service(self, service):
        return True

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
        providers = tuple(evaluator.providers())
        if len(providers) == 1:
            provider = providers[0]
            adapter = provider_adapter(provider)
            if adapter is not None and adapter[0](provider):
                return adapter[1](evaluator, provider)
        return PhysicalBinding(evaluator)
    adapter = evaluator_adapter(evaluator)
    return None if adapter is None or not adapter[0](evaluator) else adapter[1](evaluator)
