"""Exact-class optional execution integrations, registered by their owner.

Core execution never imports optional integrations to probe their availability.
Registrations are immutable, and plans freeze only entries their routes use.
"""
from dataclasses import dataclass
from inspect import getattr_static
from sys import modules
from threading import Lock

from .resident_api import ResidentBinding

_evaluators = {}
_hooks = {}
_providers = {}
_public_providers = {}
_public_lock = Lock()

# The embedded integration keeps its original internal base class name.
PhysicalBinding = ResidentBinding


@dataclass(frozen=True, eq=False)
class _PublicRegistration:
    matches: object
    binding: object
    key: object
    hook_type: type
    trusted_hook: object

    def trusts_hooks(self, hooks):
        return all(type(hook) is self.hook_type and self.trusted_hook(hook) for hook in hooks)


def register_public_provider(provider_type, *, matches, binding, key, hook_type, trusted_hook):
    if not isinstance(provider_type, type) or not isinstance(hook_type, type):
        raise TypeError('Resident provider and hook types must be classes')
    if not all(callable(callback) for callback in (matches, binding, key, trusted_hook)):
        raise TypeError('Resident provider matches, binding, key and trusted_hook must be callable')
    entry = _PublicRegistration(matches, binding, key, hook_type, trusted_hook)
    with _public_lock:
        entries = _public_providers.get(provider_type, ())
        for old in entries:
            if old.matches is matches:
                if (old.binding is binding and old.key is key and old.hook_type is hook_type
                        and old.trusted_hook is trusted_hook):
                    return
                raise ValueError('Resident provider registration is immutable')
        _public_providers[provider_type] = (*entries, entry)


def register(evaluator_type, *, trusted, binding, hook_type, trusted_hook):
    entries = ((_evaluators, evaluator_type, (trusted, binding)),
               (_hooks, hook_type, trusted_hook))
    for registry, cls, value in entries:
        if cls in registry and registry[cls] != value:
            raise ValueError('Execution adapter registration is immutable')
    for registry, cls, value in entries:
        registry[cls] = value


def register_provider(provider_type, *, trusted, binding, key):
    """Register an exact provider layout for embedded compatibility."""
    value = (trusted, binding, key)
    if provider_type in _providers and _providers[provider_type] != value:
        raise ValueError('Execution adapter registration is immutable')
    _providers[provider_type] = value


def provider_adapter(provider):
    return _providers.get(type(provider))


def provider_key(provider):
    legacy = provider_adapter(provider)
    legacy_key = None if legacy is None else legacy[2](provider)
    if legacy_key is not None:
        return tuple(id(callback) for callback in legacy), legacy_key
    public = _matching_public_provider(provider)
    return None if public is None else (public, public.key(provider))


def has_legacy_optional_integration(evaluator):
    if evaluator_adapter(evaluator) is not None:
        return True
    providers = getattr(evaluator, 'providers', None)
    return callable(providers) and any(legacy_owns_provider(item) for item in providers())


def legacy_owns_provider(provider):
    legacy = provider_adapter(provider)
    return legacy is not None and legacy[2](provider) is not None


def _matching_public_provider(provider):
    entries = _public_providers.get(type(provider), ())
    if not entries:
        return None
    composition = modules.get('pydyn.forces.composite')
    if composition is not None and type(provider) is composition.LinearCombinationForceModel:
        if any(getattr_static(provider, name, None) is not original
               for name, original in composition._RESIDENT_ORIGINALS.items()):
            return None
    selected = None
    for entry in entries:
        if entry.matches(provider):
            if selected is not None:
                return None  # An ambiguous composition stays on the checked path.
            selected = entry
    return selected


def public_registry_supported(evaluator):
    from ._execution import function
    from ..forces.evaluator import ForceEvaluator, ForceRegistry, _RESIDENT_REGISTRY_ORIGINALS
    if type(evaluator) is not ForceEvaluator:
        return False
    registry = evaluator.registry
    return type(registry) is ForceRegistry and all(
        function(getattr(registry, name)) is original
        for name, original in _RESIDENT_REGISTRY_ORIGINALS.items())


def public_resident_provider(evaluator):
    if not public_registry_supported(evaluator):
        return None
    providers = tuple(evaluator.providers())
    if len(providers) != 1 or legacy_owns_provider(providers[0]):
        return None
    provider = providers[0]
    entry = _matching_public_provider(provider)
    return None if entry is None else (provider, entry)


def evaluator_adapter(evaluator):
    return _evaluators.get(type(evaluator))


def hook_is_trusted(hook):
    check = hook_adapter(hook)
    return check is not None and check(hook)


def hook_adapter(hook):
    return _hooks.get(type(hook))


def resident_hooks_are_trusted(evaluator, hooks):
    public = public_resident_provider(evaluator) if hooks else None
    if public is None:
        return all(hook_is_trusted(hook) for hook in hooks)
    return public[1].trusts_hooks(hooks)


def resident_binding(evaluator):
    """Build a binding and return its public registration, when selected."""
    from ..forces.evaluator import ForceEvaluator
    if type(evaluator) is ForceEvaluator:
        providers = tuple(evaluator.providers())
        if len(providers) == 1:
            provider = providers[0]
            adapter = provider_adapter(provider)
            if adapter is not None and adapter[0](provider):
                return adapter[1](evaluator, provider), None
        public = public_resident_provider(evaluator)
        if public is not None:
            provider, entry = public
            binding = entry.binding(evaluator, provider)
            if not isinstance(binding, ResidentBinding):
                raise TypeError('A public resident adapter must return a ResidentBinding')
            return binding, entry
        return PhysicalBinding(evaluator), None
    adapter = evaluator_adapter(evaluator)
    binding = None if adapter is None or not adapter[0](evaluator) else adapter[1](evaluator)
    return binding, None
