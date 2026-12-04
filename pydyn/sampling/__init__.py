"""Compatibility imports for the canonical :mod:`pydyn.bias` package.

New CV and bias code belongs to pydyn.bias. Legacy dotted imports resolve to
the same module objects, without loading Torch at package import time.
"""
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


class _BiasAliasLoader(Loader):
    def __init__(self, canonical, canonical_spec):
        self.canonical = canonical
        self.canonical_spec = canonical_spec

    def create_module(self, spec):
        module = import_module(self.canonical)
        self.canonical_spec = module.__spec__
        return module

    def exec_module(self, module):
        # importlib temporarily assigns the alias spec to the returned object.
        # Preserve canonical metadata and resource loaders on the shared module.
        module.__spec__ = self.canonical_spec
        module.__loader__ = self.canonical_spec.loader


class _BiasAliases(MetaPathFinder):
    _pydyn_bias_alias = True

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(__name__ + '.') or fullname == __name__ + '.__main__':
            return None
        canonical = 'pydyn.bias' + fullname[len(__name__):]
        spec = find_spec(canonical)
        if spec is None:
            return None
        return spec_from_loader(fullname, _BiasAliasLoader(canonical, spec),
                                is_package=spec.submodule_search_locations is not None)


if not any(getattr(finder, '_pydyn_bias_alias', False) for finder in sys.meta_path):
    sys.meta_path.insert(0, _BiasAliases())


def __getattr__(name):
    return getattr(import_module('pydyn.bias'), name)


def __dir__():
    return dir(import_module('pydyn.bias'))


__all__ = import_module('pydyn.bias').__all__
