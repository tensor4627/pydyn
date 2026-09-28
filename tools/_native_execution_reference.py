"""Benchmark-only switch retaining the preceding generated CuPy execution path."""
from contextlib import contextmanager


@contextmanager
def native_path(enabled):
    from pydyn.dynamics import _native_execution
    original = _native_execution.load_native
    if not enabled:
        _native_execution.load_native = lambda: None
    try:
        yield
    finally:
        _native_execution.load_native = original
