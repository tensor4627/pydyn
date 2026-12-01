"""Resolve the previous sampling module names to the installed pyGAS modules."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


_PREFIX = "pydyn.sampling."
_MODULES = {
    "runtime": "pygas.runtime",
    "masked": "pygas.integrations.pydyn._masked",
    "integrations.pydyn": "pygas.integrations.pydyn._adapter",
    "integrations.pydyn_checkpoint": "pygas.integrations.pydyn._checkpoint",
    **{f"integrations.{name}": f"pygas.integrations.pydyn.{name}"
       for name in ("_execution", "_geometry", "_outputs")},
}
_TREES = {"base", "tools", "entrypoints"}


def load(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name != "pygas":
            raise
        raise ModuleNotFoundError(
            'PyDyn sampling requires pyGAS. Install the "pydyn[sampling]" extra.',
            name=error.name,
        ) from error


class _Alias(Loader):
    def __init__(self, target, loader):
        self.target = target
        self.loader = loader

    def exec_module(self, module):
        # Keep the canonical module, classes, and loader metadata intact.
        sys.modules[module.__name__] = load(self.target)

    def get_code(self, fullname):
        # runpy uses the alias spec with the original entry-point code and file.
        get_code = getattr(self.loader, "get_code", None)
        return None if get_code is None else get_code(self.target)


class _LegacySamplingImports(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        relative = fullname[len(_PREFIX):]
        canonical = _MODULES.get(relative)
        if canonical is None:
            if relative.split(".", 1)[0] not in _TREES:
                return None
            canonical = f"pygas.{relative}"
        load("pygas")
        spec = find_spec(canonical)
        if spec is None:
            return None
        alias = spec_from_loader(fullname, _Alias(canonical, spec.loader), origin=spec.origin,
                                 is_package=spec.submodule_search_locations is not None)
        alias.has_location = spec.has_location
        return alias


sys.meta_path.insert(0, _LegacySamplingImports())
