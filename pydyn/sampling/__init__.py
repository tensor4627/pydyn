"""Compatibility imports for the optional pyGAS sampling dependency.

New code can import scientific APIs from :mod:`pygas` and engine bindings from
:mod:`pygas.integrations.pydyn`. Importing this namespace alone stays lightweight.
"""

from ._compat import load

_EXPORTS = {
    "BiasRuntime": "pygas.runtime",
    "SamplingConfig": "pygas.runtime",
    "PyGASForceModel": "pygas.integrations.pydyn",
    "BiasedForceEvaluator": "pygas.integrations.pydyn",
    "save_checkpoint": "pygas.integrations.pydyn",
    "load_checkpoint": "pygas.integrations.pydyn",
    "PairedCheckpointWriter": "pygas.integrations.pydyn",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(load(_EXPORTS[name]), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
