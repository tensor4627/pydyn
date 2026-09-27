"""Explicit, typed operator descriptions for preparation-time CUDA compilation."""
from .ir import PointwiseProgram, Store, field, timestep, fma, exp, expm1, sqrt

__all__ = ['PointwiseProgram', 'Store', 'field', 'timestep', 'fma', 'exp', 'expm1', 'sqrt']

# Import on demand so constructing/inspecting IR does not initialize CUDA.
def __getattr__(name):
    if name == 'PointwiseOp':
        from .operators import PointwiseOp
        return PointwiseOp
    raise AttributeError(name)

__all__.append('PointwiseOp')

from .registry import register_pointwise
__all__.append("register_pointwise")
from .report import format_execution_plan
__all__.append('format_execution_plan')
