"""Lazy compatibility imports for the external pyGAS sampling package."""

from importlib import import_module

_EXPORTS = {
    "BiasRuntime": "pygas.runtime",
    "SamplingConfig": "pygas.runtime",
    "PyGASForceModel": "pygas.pydyn",
    "save_checkpoint": "pydyn.bias._checkpoint",
    "load_checkpoint": "pydyn.bias._checkpoint",
}
_MIGRATIONS = {
    "BiasedForceEvaluator": (
        "Compose the physical and pyGAS providers in LinearCombinationForceModel "
        "and pass it to ForceEvaluator.from_model(). Add the bias to Simulation.hooks."
    ),
    "PairedCheckpointWriter": (
        "Schedule pygas.pydyn.save_checkpoint(sim, path, physical_id=...) with "
        "Simulation.attach(callback, interval=...)."
    ),
}


def _load_pygas(module_name):
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name and (module_name == error.name or module_name.startswith(error.name + ".")):
            raise ImportError(
                f"PyDyn sampling needs an external pyGAS installation providing {module_name}. "
                "Install a compatible pyGAS wheel or source checkout in this Python environment."
            ) from error
        raise


def __getattr__(name):
    if name in _MIGRATIONS:
        raise ImportError(f"pydyn.bias.{name} was removed. {_MIGRATIONS[name]}")
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = _EXPORTS[name]
    module = _load_pygas(module_name) if module_name.startswith("pygas.") else import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _EXPORTS.keys())


__all__ = list(_EXPORTS)
