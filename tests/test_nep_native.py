"""Optional CUDA integration checks. Set PYDYN_NEP_LIBRARY and PYDYN_NEP_MODEL."""
import os
import gc
import pytest
import numpy as np

cp = pytest.importorskip("cupy")
from ase.build import bulk
from pydyn import State, NEPForceModel


@pytest.fixture
def pair():
    if not os.environ.get("PYDYN_NEP_LIBRARY") or not os.environ.get("PYDYN_NEP_MODEL"):
        pytest.skip("native NEP model/library not configured")
    model = NEPForceModel(os.environ["PYDYN_NEP_MODEL"], fixed_cell=True)
    state = State().from_atoms(bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(2))
    return model, state


def test_force_energy_derivative(pair):
    model, state = pair
    state.r[0,0] += 0.08
    model.compute(state)
    force = float(model.results["forces"][0,0])
    # Native NEP uses FP32 descriptors/site energies: a 5-point stencil
    # permits a larger displacement without leading O(h^2) truncation error.
    eps = 0.01
    origin = float(state.r[0,0])
    energy = {}
    for k in (-2,-1,1,2):
        state.r[0,0] = origin+k*eps
        model.compute(state, properties=["potential_energy"])
        energy[k] = float(model.results["potential_energy"])
    derivative = (energy[-2]-8*energy[-1]+8*energy[1]-energy[2])/(12*eps)
    assert abs(force+derivative) < 0.003


def test_updates_cell_and_species(pair):
    model, state = pair
    model.compute(state)
    old = float(model.results["potential_energy"])
    state.box *= 1.02; state.r *= 1.02
    model.compute(state)
    assert abs(float(model.results["potential_energy"])-old) > 0.01
    state.atomic_number[0] = 1
    with pytest.raises(ValueError, match="elements"):
        model.compute(state)


def test_buffer_owner_survives_resize_and_model_deletion(pair):
    model, state = pair
    model.compute(state)
    saved = model.results["forces"]
    copy = saved.copy()
    other = State().from_atoms(bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(3))
    model.compute(other)
    del model; gc.collect()
    cp.testing.assert_array_equal(saved, copy)


def test_reject_stream_dtype_property(pair):
    model, state = pair
    with cp.cuda.Stream(non_blocking=True):
        with pytest.raises(ValueError, match="stream"):
            model.compute(state)
    with pytest.raises(ValueError, match="property"):
        model.compute(state, properties=["spin_torques"])
    state.r = state.r.astype(cp.float32)
    with pytest.raises(ValueError, match="FP64"):
        model.compute(state)


def test_fresh_and_regular_agree(pair):
    model, state = pair
    model.compute(state)
    state.r[1,2] += 0.01
    model.compute_fresh(state)
    fresh = {k: v.copy() for k,v in model.results.items()}
    model.compute(state)
    for k,v in fresh.items():
        cp.testing.assert_allclose(v, model.results[k], atol=1e-6, rtol=1e-6)


def test_standard_and_optimized_integrators(pair):
    from types import SimpleNamespace
    from pydyn.forces import ForceEvaluator
    from pydyn.dynamics import VelocityVerlet, OptimizedVelocityVerlet
    model, state = pair
    state.r[0,0] += 0.04
    other = state.copy()
    second = NEPForceModel(os.environ["PYDYN_NEP_MODEL"])
    normal = VelocityVerlet(ForceEvaluator.from_model(second))
    fast = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
    context = SimpleNamespace(constraints=[])
    for _ in range(20):
        normal.step(other, context, 0.001)
        fast.step(state, context, 0.001)
    cp.testing.assert_allclose(state.r, other.r, atol=2e-7, rtol=0)
    cp.testing.assert_allclose(state.p, other.p, atol=2e-4, rtol=0)
