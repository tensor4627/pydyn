"""Dynamics drivers, initializers, ensembles, and operators."""

from importlib import import_module

from .ensembles import __all__ as _ensemble_exports

_LAZY_EXPORTS = {name: ".ensembles" for name in _ensemble_exports}
_LAZY_EXPORTS.update({
    "Simulation": ".driver",
    "ParallelSimulation": ".parallel",
    "SimulationHook": ".hooks",
    "VelocityInitializer": ".initializer",
    "MaxwellBoltzmannDistribution": ".initializer",
    "TSPINMaxwellBoltzmannDistribution": ".initializer",
})

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
