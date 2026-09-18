"""Native sampling tools backed by the pinned pyGAS main implementation.

Import CVs and biases from :mod:`pydyn.sampling.base`. The package itself stays
lightweight and does not load Torch, CUDA or optional analysis dependencies.
"""

from importlib import import_module

_EXPORTS = {
    "BiasRuntime": ".runtime",
    "SamplingConfig": ".runtime",
    "PyGASForceModel": ".integrations.pydyn",
    "BiasedForceEvaluator": ".integrations.pydyn",
    "save_checkpoint": ".integrations.pydyn_checkpoint",
    "load_checkpoint": ".integrations.pydyn_checkpoint",
    "PairedCheckpointWriter": ".integrations.pydyn_checkpoint",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
