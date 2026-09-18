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
    model = NEPForceModel(os.environ["PYDYN_NEP_MODEL"], fixed_cell=True, neighbor_backend="gpumd")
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


def test_property_reads_reuse_one_native_packet(pair):
    model, state = pair
    model.compute(state, properties=["virial"])
    original = {k: v.copy() for k, v in model.results.items()}
    assert set(original) == {"forces", "virial", "potential_energy"}
    for prop in original:
        model.compute(state, properties=[prop])
        cp.testing.assert_array_equal(model.results[prop], original[prop])
    assert model.evaluation_count == 1 and model.type_mapping_count == 1
    # Momentum updates do not affect a geometry-only potential.
    state.p += 0.01
    model.compute(state)
    assert model.evaluation_count == 1
    for field in ("r", "box", "pbc", "atomic_number"):
        if field == "r": state.r[0, 0] += 0.02
        elif field == "box": state.box[0, 0] *= 1.001
        elif field == "pbc": state.pbc[2] = False
        else: state.atomic_number[0] = 7 if int(state.atomic_number[0]) == 31 else 31
        before = model.evaluation_count
        model.compute(state)
        assert model.evaluation_count == before + 1, field
        packet = {k: v.copy() for k, v in model.results.items()}
        model.invalidate_results()
        model.compute(state)
        for prop in packet:
            # Native atomic accumulation can vary at FP64 roundoff on rerun;
            # cache hits above must still be bitwise identical.
            cp.testing.assert_allclose(model.results[prop], packet[prop], rtol=0, atol=1e-12)
    assert model.type_mapping_count == 2


def test_fresh_cannot_leave_a_stale_exact_cache(pair):
    model, state = pair
    model.compute(state)
    state.r[0, 0] += 0.01
    model.compute_fresh(state, properties=["forces"])
    assert model.state is None
    model.compute(state)
    assert model.evaluation_count == 3
    model.publish_fresh_cache = True
    state.r[0, 0] += 0.01
    model.compute_fresh(state, properties=["forces"])
    model.compute(state, properties=["virial"])
    assert model.evaluation_count == 4


def test_invalid_request_clears_cached_results(pair):
    model, state = pair
    model.compute(state)
    with pytest.raises(ValueError, match="property"):
        model.compute(state, properties=["bad"])
    assert model.results == {} and model.state is None


@pytest.mark.parametrize("repeat", [2, 4])
def test_device_box_parity_and_no_box_download(pair, repeat, monkeypatch):
    model, _ = pair
    if not model.uses_device_box:
        pytest.skip("rebuild native library for device box")
    model.fixed_cell = False
    reference = NEPForceModel(model.model_file, library=os.environ["PYDYN_NEP_LIBRARY"], device_box=False,
                              neighbor_backend="gpumd")
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat)
    atoms.positions += np.random.default_rng(83).normal(0, 0.015, atoms.positions.shape)
    state = State().from_atoms(atoms)
    asnumpy = cp.asnumpy
    def no_box_download(array, *args, **kwargs):
        assert array is not state.box, "device box was downloaded"
        return asnumpy(array, *args, **kwargs)
    for stage in range(5):
        if stage == 1:
            strain = cp.asarray([[1., .04, .02], [0., .99, .01], [0., 0., 1.01]])
            state.box = state.box @ strain
            state.r = state.r @ strain
        elif stage == 2:
            # Repeat=4 crosses the native large/small box route boundary.
            state.box *= .8; state.r *= .8
        elif stage == 3:
            state.box *= 1.3; state.r *= 1.3
            state.r[0] += 2*state.box[0]
        elif stage == 4:
            state.pbc[2] = False
        with monkeypatch.context() as patch:
            patch.setattr(cp, "asnumpy", no_box_download)
            model.compute(state)
        reference.compute(state)
        for prop in model.results:
            cp.testing.assert_allclose(model.results[prop], reference.results[prop], rtol=1e-6, atol=2e-5)


@pytest.mark.parametrize("bad", [np.zeros((3,3)), np.diag([-1.,1.,1.]), np.full((3,3), np.nan)])
def test_device_box_failure_can_restore_previous_geometry(pair, bad):
    model, state = pair
    if not model.uses_device_box:
        pytest.skip("rebuild native library for device box")
    model.compute(state)
    expected = model.results["forces"].copy()
    good = state.box.copy()
    state.box = cp.asarray(bad)
    with pytest.raises(RuntimeError, match="cell"):
        model.compute(state)
    assert not model.results
    state.box = good
    model.compute(state)
    cp.testing.assert_allclose(model.results["forces"], expected, rtol=0, atol=1e-12)


def test_standard_and_optimized_integrators(pair):
    from types import SimpleNamespace
    from pydyn.forces import ForceEvaluator
    from pydyn.dynamics import VelocityVerlet, OptimizedVelocityVerlet
    model, state = pair
    state.r[0,0] += 0.04
    other = state.copy()
    second = NEPForceModel(os.environ["PYDYN_NEP_MODEL"], neighbor_backend="gpumd")
    normal = VelocityVerlet(ForceEvaluator.from_model(second))
    fast = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
    context = SimpleNamespace(constraints=[])
    for _ in range(20):
        normal.step(other, context, 0.001)
        fast.step(state, context, 0.001)
    cp.testing.assert_allclose(state.r, other.r, atol=2e-7, rtol=0)
    cp.testing.assert_allclose(state.p, other.p, atol=2e-4, rtol=0)
