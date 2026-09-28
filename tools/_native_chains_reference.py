"""Benchmark-only selection of the preceding affine-only native plan."""
from contextlib import contextmanager


@contextmanager
def chain_path(enabled):
    from pydyn.dynamics import _native_chains
    original=_native_chains.compile_nodes
    if not enabled:
        _native_chains.compile_nodes=lambda sim,module: {}
    try:
        yield
    finally:
        _native_chains.compile_nodes=original
