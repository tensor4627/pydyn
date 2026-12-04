"""Scientific definitions and lifecycle regressions for fixed-spin DMI."""

import cupy as cp
import numpy as np
import pytest

from pydyn import State, SimulationContext
from pydyn.state import SpinExtension
from pydyn.forces import ForceEvaluator, InterfacialDMIForceModel
from pydyn.forces.properties import MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES
from pydyn.dynamics.ensembles.spin import SIBSpinOp


def make_state():
    direction = np.asarray([[1., .2, .1], [.1, .8, -.3], [-.3, .2, 1.]])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return State(
        r=cp.asarray([[0., 0., 0.], [1., .2, .1], [.3, 1., -.1], [0., 0., 1.]]),
        p=cp.zeros((4, 3)), m=cp.ones(4), box=cp.eye(3) * 8,
        atomic_number=cp.asarray([26, 26, 26, 13]), pbc=cp.zeros(3, dtype=bool),
        extensions=[SpinExtension(cp.asarray(np.vstack((direction * np.asarray([1., 2., 3.])[:, None], np.zeros(3)))))])


BONDS = np.asarray([[0, 1], [1, 2], [0, 2], [0, 3]])
NORMALS = np.asarray([[.1, .2, 1.], [.2, -.1, 1.], [0., .1, 1.], [1., 0., 1.]])


def model(**kwargs):
    return InterfacialDMIForceModel(BONDS, normals=NORMALS, **kwargs)


def values(provider, state):
    return ForceEvaluator.from_model(provider).compute(state, SimulationContext(), properties=None)


def oracle(state, bonds=BONDS, normals=NORMALS, J=.001, D0=.00055):
    """Independent CPU scalar triple products, no provider helper reuse."""
    r, s = cp.asnumpy(state.r), cp.asnumpy(state.spin.vector)
    mu = cp.asnumpy(state.spin.magnitude)
    result, energy = np.zeros_like(s), 0.
    for (i, j), normal in zip(bonds, normals):
        if mu[i] == 0 or mu[j] == 0:
            continue
        axis = r[j] - r[i]
        axis /= np.linalg.norm(axis)
        n = normal / np.linalg.norm(normal)
        d = D0 * np.cross(n, axis)
        energy -= J * np.dot(s[i], s[j]) + np.linalg.det(np.stack((d, s[i], s[j])))
        result[i] += J * s[j] - np.cross(d, s[j])
        result[j] += J * s[i] + np.cross(d, s[i])
    fm = np.zeros_like(s)
    fm[mu > 0] = result[mu > 0] / mu[mu > 0, None]
    return energy, fm, result


def test_energy_complete_force_and_nonunit_finite_difference():
    state = make_state()
    state.spin.vector[:3] *= cp.asarray([.8, .6, .9])[:, None]
    provider = model()
    out = values(provider, state)
    energy, fm, field = oracle(state)
    np.testing.assert_allclose(float(out[MAGNETIC_ENERGY]), energy, atol=1e-18)
    cp.testing.assert_allclose(out[MAGNETIC_FORCES], fm, atol=1e-18)
    cp.testing.assert_allclose(out[SPIN_TORQUES], field, atol=1e-18)
    saved_force = out[MAGNETIC_FORCES].copy()
    h = 1e-5
    for i in range(3):
        for axis in range(3):
            original = float(state.spin.vector[i, axis])
            delta = h / float(state.spin.magnitude[i])
            state.spin.vector[i, axis] = original + delta
            ep = float(values(provider, state)[MAGNETIC_ENERGY])
            state.spin.vector[i, axis] = original - delta
            em = float(values(provider, state)[MAGNETIC_ENERGY])
            state.spin.vector[i, axis] = original
            assert -(ep - em) / (2 * h) == pytest.approx(float(saved_force[i, axis]), abs=1e-12)


def test_half_bond_sign_and_normal_reversal():
    state = make_state()
    direct = values(model(), state)
    reverse = InterfacialDMIForceModel(BONDS[:, ::-1], normals=NORMALS)
    for key, value in values(reverse, state).items():
        cp.testing.assert_allclose(value, direct[key], atol=1e-18)
    plus = values(model(J=0.), state)
    minus = values(InterfacialDMIForceModel(BONDS, normals=-NORMALS, J=0.), state)
    for key in plus:
        cp.testing.assert_allclose(minus[key], -plus[key], atol=1e-18)
    # A single analytic triple product fixes both endpoint signs.
    state.spin.vector[0] = cp.asarray([1., 0., 0.])
    state.spin.vector[1] = cp.asarray([0., 1., 0.])
    p = InterfacialDMIForceModel([[0, 1]], d_vectors=[[0., 0., .00055]], J=0.)
    out = values(p, state)
    assert float(out[MAGNETIC_ENERGY]) == pytest.approx(-.00055)
    cp.testing.assert_allclose(out[SPIN_TORQUES][:2], [[.00055, 0., 0.], [0., .00055, 0.]], atol=1e-18)
    q = InterfacialDMIForceModel([[1, 0]], d_vectors=[[0., 0., -.00055]], J=0.)
    cp.testing.assert_array_equal(values(q, state)[SPIN_TORQUES], out[SPIN_TORQUES])


@pytest.mark.parametrize("reflection", [False, True])
def test_o3_axial_spin_and_polar_normal(reflection):
    state = make_state()
    original = values(model(), state)
    q, _ = np.linalg.qr(np.random.default_rng(21).normal(size=(3, 3)))
    if (np.linalg.det(q) < 0) != reflection:
        q[:, 0] *= -1
    transformed = state.copy()
    transformed.r = state.r @ cp.asarray(q.T)
    transformed.box = state.box @ cp.asarray(q.T)
    transformed.spin.vector = state.spin.vector @ cp.asarray(np.linalg.det(q) * q.T)
    out = values(InterfacialDMIForceModel(BONDS, normals=NORMALS @ q.T), transformed)
    cp.testing.assert_allclose(out[MAGNETIC_ENERGY], original[MAGNETIC_ENERGY], atol=2e-18)
    for key in (MAGNETIC_FORCES, SPIN_TORQUES):
        cp.testing.assert_allclose(out[key], original[key] @ cp.asarray(np.linalg.det(q) * q.T), atol=2e-18)


def test_permutation_including_marker_and_bond_orientation():
    state = make_state()
    out = values(model(), state)
    perm = np.asarray([3, 2, 0, 1])
    inverse = np.argsort(perm)
    other = state.copy()
    for name in ("r", "p", "m", "atomic_number"):
        setattr(other, name, getattr(state, name)[perm].copy())
    for name in ("vector", "magnitude", "inv_magnitude"):
        setattr(other.spin, name, getattr(state.spin, name)[perm].copy())
    result = values(InterfacialDMIForceModel(inverse[BONDS], normals=NORMALS,
                     magnetic_mask=other.spin.magnitude > 0), other)
    cp.testing.assert_allclose(result[MAGNETIC_ENERGY], out[MAGNETIC_ENERGY], atol=1e-18)
    for key in (MAGNETIC_FORCES, SPIN_TORQUES):
        cp.testing.assert_allclose(result[key], out[key][perm], atol=1e-18)


def test_periodic_images_self_images_and_duplicate_rejection():
    state = make_state()
    state.pbc[:] = True
    bonds = [[0, 1], [0, 1], [0, 0]]
    images = [[0, 0, 0], [1, 0, 0], [0, -1, 0]]
    provider = InterfacialDMIForceModel(bonds, images=images, d_vectors=np.zeros((3, 3)))
    out = values(provider, state)
    s = state.spin.vector
    expected = -.001 * (2 * cp.dot(s[0], s[1]) + cp.dot(s[0], s[0]))
    cp.testing.assert_allclose(out[MAGNETIC_ENERGY], expected, atol=1e-18)
    cp.testing.assert_allclose(out[SPIN_TORQUES][0], .002 * (s[1] + s[0]), atol=1e-18)
    duplicate = InterfacialDMIForceModel([[0, 1], [1, 0]], images=[[1, 0, 0], [-1, 0, 0]], normals=[0., 0., 1.])
    with pytest.raises(ValueError, match="Duplicate"):
        values(duplicate, state)
    with pytest.raises(ValueError, match="self bond"):
        values(InterfacialDMIForceModel([[0, 0]], normals=[0., 0., 1.]), state)


@pytest.mark.parametrize("mutation", ["position", "box", "normal", "D", "J", "spin", "nominal", "pbc"])
def test_exact_cache_invalidation_and_owned_old_results(mutation):
    state = make_state()
    provider = model()
    values(provider, state)
    old = provider.results[SPIN_TORQUES]
    old_copy = old.copy()
    assert provider.cache_matches(state, SimulationContext())
    if mutation == "position": state.r[1, 2] += .1
    elif mutation == "box": state.box[0, 0] += .1
    elif mutation == "normal": provider.normals[0, 0] += .1
    elif mutation == "D": provider.D0 *= 2
    elif mutation == "J": provider.J *= 2
    elif mutation == "spin": state.spin.vector[0, 2] += .1
    elif mutation == "nominal":
        state.spin.magnitude[0] *= 2
        state.spin.inv_magnitude[0] /= 2
    else: state.pbc[0] = True
    assert not provider.cache_matches(state, SimulationContext())
    values(provider, state)
    assert provider.results[SPIN_TORQUES] is not old
    cp.testing.assert_array_equal(old, old_copy)


def test_empty_bonds_masks_independence_and_invalid_inputs():
    state = make_state()
    empty = InterfacialDMIForceModel(np.empty((0, 2), dtype=int), normals=[0., 0., 1.])
    out = values(empty, state)
    assert float(out[MAGNETIC_ENERGY]) == 0.
    assert bool(cp.all(out[MAGNETIC_FORCES] == 0))
    normals = cp.asarray(NORMALS)
    mask = state.spin.magnitude > 0
    a = InterfacialDMIForceModel(BONDS, normals=normals, magnetic_mask=mask)
    b = InterfacialDMIForceModel(BONDS, normals=normals, magnetic_mask=mask)
    normals[:] = 0
    mask[:] = False
    values(a, state)
    a.normals[0] *= -1
    assert not bool(cp.array_equal(a.normals, b.normals))
    with pytest.raises(ValueError, match="markers need zero"):
        values(model(magnetic_mask=cp.ones(4, dtype=bool)), state)
    a.normals[0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        values(a, state)
    assert a.results == {} and a.state is None


class RequiredSpinsExtension(SpinExtension):
    def __init__(self, *, spins):
        if spins is None:
            raise ValueError("This extension requires initialized spins")
        super().__init__(spins=spins)


@pytest.mark.parametrize("extension_type", [SpinExtension, RequiredSpinsExtension])
def test_copy_retains_nonunit_nominal_representation_independently(extension_type):
    state = make_state()
    state.register_extension(extension_type(spins=state.spin.spins))
    state.spin.vector[:3] *= .6
    other = state.copy()
    assert type(other.spin) is extension_type
    for name in ("vector", "magnitude", "inv_magnitude"):
        cp.testing.assert_array_equal(getattr(other.spin, name), getattr(state.spin, name))
        assert getattr(other.spin, name).data.ptr != getattr(state.spin, name).data.ptr
    other.spin.vector[0] *= .5
    assert not bool(cp.array_equal(other.spin.vector, state.spin.vector))
    assert SpinExtension().copy().spins is None


def test_sib_shared_entry_preserves_nominal_midpoint_and_marker():
    state = make_state()
    nominal = state.spin.magnitude.copy()
    positions = state.r.copy()
    provider = model()
    evaluator = ForceEvaluator.from_model(provider)
    compute, calls = evaluator.compute, []
    def checked(current, context, properties=None):
        calls.append((current is state, current.spin.vector.copy()))
        cp.testing.assert_array_equal(current.spin.magnitude, nominal)
        return compute(current, context, properties)
    evaluator.compute = checked
    op = SIBSpinOp(evaluator, alpha_t=.1)
    cp.random.seed(20261020)
    for _ in range(4):
        op.apply(state, SimulationContext(target_temp=0.), .001)
    assert len(calls) == 8 and [x[0] for x in calls] == [True, False] * 4
    assert bool(cp.any(cp.linalg.norm(calls[1][1][:3], axis=1) < 1 - 1e-10))
    cp.testing.assert_allclose(cp.linalg.norm(state.spin.vector[:3], axis=1), 1., atol=2e-15)
    cp.testing.assert_array_equal(state.spin.spins[3], cp.zeros(3))
    cp.testing.assert_array_equal(state.r, positions)
