"""A composable operator whose standalone and fused kernels share one IR."""
from ..ensembles.base import Operator
from .ir import PointwiseProgram


class PointwiseOp(Operator):
    planning_mode = 'read_then_write'

    def __init__(self, program, *, label='PointwiseOp'):
        if type(program) is not PointwiseProgram or 'force' in program.reads:
            raise ValueError('PointwiseOp needs a state-only PointwiseProgram')
        if not isinstance(label, str):
            raise TypeError('label must be a string')
        self.program = program
        self.label = label
        self._compiled = None
        self._compiled_key = None

    @property
    def modifies(self):
        return self.program.writes

    def apply(self, state, context, dt):
        import cupy as cp
        from .codegen import CompiledRegion, generate_source
        key = (generate_source([self.program]), cp.cuda.runtime.getDevice())
        if key != self._compiled_key:
            self._compiled = CompiledRegion([self.program])
            self._compiled_key = key
        self._compiled.launch(state, [dt])


_ORIGINAL_APPLY = PointwiseOp.apply

_ORIGINAL_MODIFIES = PointwiseOp.modifies
