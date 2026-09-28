"""Fusion depends on data effects, not fixed ensemble identities."""
import cupy as cp
import numpy as np
import pytest
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles.base import Ensemble, PositionOp, MomentumOp
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, fma, exp
from pydyn.dynamics.compiler.ir import Expr
from pydyn.dynamics.compiler.codegen import generate_source
from pydyn.forces import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel
from ase.build import bulk


def make(ops, hooks=()):
    state = State().from_atoms(bulk('Cu', 'fcc', a=3.61, cubic=True) * (2, 2, 2))
    state.p = cp.asarray(np.random.default_rng(71).normal(0, 1, (state.N, 3)))
    ensemble = Ensemble()
    ensemble.op_list = ops
    return Simulation(state, SimulationContext(), .0003, [], ensemble, hooks=hooks)


def damp(rate):
    return PointwiseOp(PointwiseProgram((Store('p', field('p') * exp(-rate * timestep())),)), label='Damping')


def test_negative_literal_negation_compiles_and_executes():
    from pydyn.dynamics.compiler.ir import literal
    op = PointwiseOp(PointwiseProgram((Store('p', -literal(-1.)),)))
    sim = make([(op, 1.)])
    sim.prepare()
    sim.run(1)
    cp.testing.assert_array_equal(sim.state.p, cp.ones_like(sim.state.p))


def test_signed_zero_recompiles_and_invalidates_prepared_program():
    from pydyn.dynamics.compiler.ir import literal
    positive = PointwiseProgram((Store('p', literal(0.)),))
    negative = PointwiseProgram((Store('p', literal(-0.)),))
    op = PointwiseOp(positive)
    sim = make([(op, 1.)])
    op.apply(sim.state, sim.conditions, sim.dt)
    op.program = negative
    op.apply(sim.state, sim.conditions, sim.dt)
    assert bool(cp.signbit(sim.state.p).all())
    sim.prepare()
    op.program = positive
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(1)


@pytest.mark.parametrize('sequence', ['pp', 'dp', 'pd', 'dpdp', 'zero_negative'])
def test_arbitrary_combinations_match_independent_kernels(sequence):
    def ops():
        choices = {'p': lambda: PositionOp(), 'd': lambda: damp(.3)}
        if sequence == 'zero_negative': return [(damp(.1), 0.), (PositionOp(), -.7), (damp(.2), 1.2)]
        return [(choices[c](), .3 + i*.2) for i, c in enumerate(sequence)]
    reference, prepared = make(ops()), make(ops())
    before = prepared.state.copy()
    report = prepared.prepare()
    assert prepared.step_count == 0
    cp.testing.assert_array_equal(before.r, prepared.state.r)
    cp.testing.assert_array_equal(before.p, prepared.state.p)
    kernels = [r for r in report['operator_compilation'] if r['kind'].endswith('kernel')]
    assert len(kernels) == 1 and kernels[0]['kind'] == 'fused_kernel'
    reference.run(5); prepared.run(5)
    cp.testing.assert_allclose(reference.state.r, prepared.state.r, rtol=0, atol=1e-13)
    cp.testing.assert_allclose(reference.state.p, prepared.state.p, rtol=0, atol=1e-13)
    region = prepared._execution_plan.compiler_regions[0][0].compiled_region
    assert region.launch_count == 5
    assert region.source == kernels[0]['cuda_source']


def test_force_requests_and_geometry_notifications_remain_boundaries():
    def setup(events):
        evaluator = ForceEvaluator.from_model(EMTForceModel())
        class Hook:
            def geometry_changed(self, state, context, fields):
                events.append((fields, cp.asnumpy(state.r).copy()))
        return make([(MomentumOp(evaluator), .5), (PositionOp(), 1.),
                     (MomentumOp(evaluator), .5)], hooks=[Hook()])
    events_a, events_b = [], []
    reference, prepared = setup(events_a), setup(events_b)
    report = prepared.prepare()
    assert [x['operator_indices'] for x in report['operator_compilation']] == [[0, 1], [2]]
    reference.run(4); prepared.run(4)
    assert len(events_a) == len(events_b) == 4
    cp.testing.assert_allclose(reference.state.r, prepared.state.r, rtol=0, atol=1e-12)
    cp.testing.assert_allclose(reference.state.p, prepared.state.p, rtol=0, atol=1e-12)
    for a, b in zip(events_a, events_b):
        assert a[0] == b[0]
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-12)


def test_two_geometry_updates_are_not_fused_across_hook():
    calls = []
    class Hook:
        def geometry_changed(self, state, context, fields): calls.append(state.r.copy())
    sim = make([(PositionOp(), .4), (PositionOp(), .6)], hooks=[Hook()])
    report = sim.prepare()
    assert [r['operator_indices'] for r in report['operator_compilation']] == [[0], [1]]
    sim.run(1)
    assert len(calls) == 2
    assert not cp.array_equal(calls[0], calls[1])


def test_ir_mutation_requires_reprepare():
    op = damp(.3)
    sim = make([(op, 1.), (PositionOp(), 1.)])
    sim.prepare()
    op.program = damp(.4).program
    with pytest.raises(RuntimeError, match='prepare'): sim.run(1)
    assert sim.step_count == 0
    sim.prepare(); sim.run(1)


def test_opaque_node_preserves_order_and_checks():
    calls = []
    class Custom(PositionOp):
        def apply(self, state, context, dt):
            calls.append(cp.asnumpy(state.r).copy())
            super().apply(state, context, dt)
    sim = make([(PositionOp(), 1.), (Custom(), 1.), (PositionOp(), 1.)])
    report = sim.prepare()
    assert [r['kind'] for r in report['operator_compilation']] == ['standalone_kernel', 'boundary', 'standalone_kernel']
    sim.run(2)
    assert len(calls) == 2


def test_nondefault_stream_and_current_arrays():
    a, b = make([(damp(.2), 1.), (PositionOp(), 1.)]), make([(damp(.2), 1.), (PositionOp(), 1.)])
    b.prepare()
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        a.state.p = cp.ones_like(a.state.p) * 2
        b.state.p = cp.ones_like(b.state.p) * 2
        a.run(3); b.run(3)
        stream.synchronize()
    cp.testing.assert_allclose(a.state.r, b.state.r, rtol=0, atol=1e-13)
    cp.testing.assert_allclose(a.state.p, b.state.p, rtol=0, atol=1e-13)


def test_aliasing_selects_reference_before_mutation():
    sim = make([(PositionOp(), 1.)])
    sim.state.r = sim.state.p
    report = sim.prepare()
    assert report['operator_compilation'][0]['kind'] == 'boundary'
    before = sim.state.r.copy()
    expected = before + sim.dt * before / sim.state.m[:, None]
    sim.run(1)
    cp.testing.assert_allclose(sim.state.r, expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize('expr', [Expr('field', ('r; bad()',)), Expr('call', ('raw CUDA',)), Expr('constant', (float('nan'),))])
def test_no_raw_source_or_invalid_ir(expr):
    with pytest.raises(ValueError): PointwiseProgram((Store('r', expr),))


def test_codegen_matches_standalone_and_fused_math():
    program = damp(.2).program
    source = generate_source([program, program])
    assert '__dmul_rn' in source and 'exp(' in source
    assert source.count('p[i] =') == 1
    assert 'Original operator 0' in source and 'Original operator 1' in source


def test_bounded_regions_and_independent_numpy_reference():
    rate = .17
    sim = make([(damp(rate), .5)] * 10)
    initial = cp.asnumpy(sim.state.p)
    report = sim.prepare()
    assert [len(r['operator_indices']) for r in report['operator_compilation']] == [8, 2]
    sim.run(3)
    expected = initial.copy()
    for _ in range(30):
        expected *= np.exp(-rate * sim.dt * .5)
    np.testing.assert_allclose(cp.asnumpy(sim.state.p), expected, rtol=2e-14, atol=1e-14)


def test_runtime_alias_fallback_preserves_original_order():
    sim = make([(PositionOp(), .3), (PositionOp(), .7)])
    sim.prepare()
    sim.state.r = sim.state.p
    expected = sim.state.r.copy()
    for scale in (.3, .7):
        expected += sim.dt * scale * expected / sim.state.m[:, None]
    sim.run(1)
    cp.testing.assert_allclose(sim.state.r, expected, atol=1e-13, rtol=0)
    assert sim._execution_plan.compiler_regions[0][0].compiled_region.launch_count == 0


def test_overridden_builtin_is_never_lowered(monkeypatch):
    calls = []
    original = PositionOp.apply
    def overridden(self, state, context, dt):
        calls.append(dt)
        original(self, state, context, dt)
    monkeypatch.setattr(PositionOp, 'apply', overridden)
    sim = make([(PositionOp(), 1.)])
    report = sim.prepare()
    assert report['operator_compilation'][0]['kind'] == 'boundary'
    sim.run(2)
    assert calls == [sim.dt, sim.dt]


def test_declared_ir_does_not_revalidate_structure_each_step(monkeypatch):
    from pydyn.dynamics import _execution
    sim = make([(damp(.2), .5), (PositionOp(), 1.)])
    sim.prepare()
    calls = []
    original = _execution.signature
    def count(current):
        calls.append(current.step_count)
        return original(current)
    monkeypatch.setattr(_execution, 'signature', count)
    sim.run(3)
    assert calls == [0]  # Entry validation; generated arithmetic cannot run Python callbacks.


def test_force_array_is_borrowed_readonly_and_bound_each_launch():
    from pydyn.dynamics.compiler.codegen import CompiledRegion
    from pydyn.dynamics.compiler.planner import lower
    sim = make([])
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    program, reason = lower(MomentumOp(evaluator))
    assert reason is None
    kernel = CompiledRegion([program])
    force = cp.arange(sim.state.N * 3, dtype=cp.float64).reshape(sim.state.N, 3)
    saved = force.copy()
    before = sim.state.p.copy()
    kernel.launch(sim.state, [sim.dt], force)
    cp.testing.assert_array_equal(force, saved)
    assert not cp.array_equal(before, sim.state.p)
    sim.state.p = before.copy()
    kernel.launch(sim.state, [sim.dt], cp.zeros_like(force))
    cp.testing.assert_array_equal(sim.state.p, before)


def test_class_effect_override_retains_original_notifications(monkeypatch):
    monkeypatch.setattr(PositionOp, 'modifies', ())
    calls = []
    class Hook:
        def geometry_changed(self, *args):
            calls.append(True)
    sim = make([(PositionOp(), 1.)], hooks=[Hook()])
    report = sim.prepare()
    assert report['operator_compilation'][0]['kind'] == 'boundary'
    sim.run(1)
    assert calls == []
