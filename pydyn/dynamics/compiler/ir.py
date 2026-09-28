"""Immutable FP64 pointwise IR. No Python or CUDA source is accepted."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, eq=False)
class Expr:
    kind: str
    args: tuple

    def _key(self):
        return (self.kind, float(self.args[0]).hex()) if self.kind == 'constant' else (self.kind, self.args)

    def __eq__(self, other):
        return type(other) is Expr and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __add__(self, other): return expression('add', self, other)
    def __radd__(self, other): return expression('add', other, self)
    def __sub__(self, other): return expression('sub', self, other)
    def __rsub__(self, other): return expression('sub', other, self)
    def __mul__(self, other): return expression('mul', self, other)
    def __rmul__(self, other): return expression('mul', other, self)
    def __truediv__(self, other): return expression('div', self, other)
    def __neg__(self): return expression('neg', self)


def literal(value):
    if isinstance(value, Expr):
        return value
    if type(value) not in (float, int) or not math.isfinite(float(value)):
        raise ValueError('IR constants must be finite real numbers')
    return Expr('constant', (float(value),))


def expression(kind, *args):
    return Expr(kind, tuple(literal(arg) for arg in args))


def field(name):
    """Load r/p/force at the current component, or m at its atom index."""
    return Expr('field', (name,))


def timestep():
    return Expr('parameter', ('dt',))


def fma(a, b, c):
    """An explicitly rounded fused multiply-add, not implicit contraction."""
    return expression('fma', a, b, c)


def exp(value): return expression('exp', value)
def expm1(value): return expression('expm1', value)
def sqrt(value): return expression('sqrt', value)


@dataclass(frozen=True)
class Store:
    target: str
    value: Expr


_ARITY = {'add': 2, 'sub': 2, 'mul': 2, 'div': 2, 'neg': 1,
          'exp': 1, 'expm1': 1, 'sqrt': 1, 'fma': 3}


@dataclass(frozen=True)
class PointwiseProgram:
    """Ordered component-local stores; scalar intermediates remain FP64.

    Each store updates the value seen by subsequent statements. Writes are
    restricted to r/p. Cross-atom gathers, reductions and arbitrary side effects
    cannot be expressed by this IR and must remain external execution nodes.
    """
    statements: tuple

    def __post_init__(self):
        if type(self.statements) is not tuple or not 1 <= len(self.statements) <= 32:
            raise ValueError('Use a tuple of 1..32 Store statements')
        budget = [256]
        def check(expr, depth=0):
            budget[0] -= 1
            if type(expr) is not Expr or type(expr.args) is not tuple or depth > 32 or budget[0] < 0:
                raise ValueError('Invalid or oversized pointwise expression')
            if expr.kind == 'constant':
                if len(expr.args) != 1 or type(expr.args[0]) not in (float, int):
                    raise ValueError('Invalid constant')
                literal(expr.args[0])
            elif expr.kind == 'field':
                if len(expr.args) != 1 or expr.args[0] not in ('r', 'p', 'm', 'force'):
                    raise ValueError('Unsupported pointwise field')
            elif expr.kind == 'parameter':
                if expr.args not in (('dt',), ('kick',)):
                    raise ValueError('Unsupported scalar parameter')
            elif expr.kind in _ARITY and len(expr.args) == _ARITY[expr.kind]:
                for child in expr.args: check(child, depth + 1)
            else:
                raise ValueError('Unsupported expression instruction')
        for statement in self.statements:
            if type(statement) is not Store or statement.target not in ('r', 'p'):
                raise ValueError('Pointwise stores must target r or p')
            check(statement.value)

    @property
    def writes(self):
        return tuple(dict.fromkeys(s.target for s in self.statements))

    @property
    def reads(self):
        result = set()
        def visit(expr):
            if expr.kind == 'field': result.add(expr.args[0])
            elif expr.kind not in ('constant', 'parameter'):
                for child in expr.args: visit(child)
        for statement in self.statements: visit(statement.value)
        return frozenset(result)

    @property
    def operation_count(self):
        def count(expr):
            if expr.kind in ('constant', 'field', 'parameter'): return 0
            return 1 + sum(count(child) for child in expr.args)
        return sum(count(statement.value) for statement in self.statements)
