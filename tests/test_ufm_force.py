"""Uhlenbeck--Ford energy, force, virial and species contracts."""
import math

import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import State
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.forces.ufm_force import UFMForceModel, UFMParameter
from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList


class RawPacketNeighbor:
    list_type = "half"

    def __init__(self, packet, cutoff=5.0):
        self.packet = packet
        self.cutoff = cutoff

    def find_neighbor(self, state):
        return self.packet


class FixedHalfNeighbor:
    list_type = "half"

    def __init__(self, i, j, offsets, cutoff=5.0):
        self.packet = (cp.asarray(i, dtype=cp.int32), cp.asarray(j, dtype=cp.int32),
                       cp.asarray(offsets, dtype=cp.float64).reshape(-1, 3))
        self.cutoff = cutoff

    def find_neighbor(self, state):
        return self.packet


def pair_state(distance=1.2, numbers=(1, 1)):
    atoms = Atoms(numbers=numbers, positions=[[0, 0, 0], [distance, 0, 0]],
                  cell=[20, 20, 20], pbc=True)
    return State().from_atoms(atoms)


def evaluate(model, state):
    model.compute(state, None, [POTENTIAL_ENERGY, FORCES, VIRIAL])
    return model.results


def test_parameter_values_must_be_explicit_parameter_objects():
    neighbor = FixedHalfNeighbor([0], [1], [[0, 0, 0]])
    for value in ((1.0, 1.0, 4.0), [1.0, 1.0, 4.0], np.asarray([1.0, 1.0, 4.0])):
        with pytest.raises(TypeError, match="UFM values"):
            UFMForceModel(neighbor, {(1, 1): value})


def test_reversed_pair_keys_are_rejected_as_duplicates():
    parameter = UFMParameter(1.0, 1.0, 4.0)
    with pytest.raises(ValueError, match="duplicate"):
        UFMForceModel(
            FixedHalfNeighbor([0], [1], [[0, 0, 0]]),
            {(1, 2): parameter, (2, 1): parameter},
        )


def test_full_neighbor_list_is_rejected():
    neighbor = FixedHalfNeighbor([0], [1], [[0, 0, 0]])
    neighbor.list_type = "full"
    with pytest.raises(ValueError, match="half"):
        UFMForceModel(neighbor, {(1, 1): UFMParameter(1.0, 1.0, 4.0)})


def test_scaled_parameters_and_parameter_domains():
    value = UFMParameter.scaled(p=100, temperature=2000, sigma=1.4, shifted=True)
    assert value.epsilon == pytest.approx(100 * 8.617333262145e-5 * 2000)
    assert value.cutoff == pytest.approx(5.6)
    assert value.shifted is True
    with pytest.raises(TypeError, match="shifted"):
        UFMParameter(1, 1, 4, shifted=1)
    for bad in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            UFMParameter(bad, 1, 2)


def test_neighbor_packet_validation_is_strict_and_failure_is_atomic():
    state = pair_state()
    valid = (
        cp.asarray([0], dtype=cp.int32),
        cp.asarray([1], dtype=cp.int32),
        cp.zeros((1, 3), dtype=cp.float64),
    )
    neighbor = RawPacketNeighbor(valid)
    model = UFMForceModel(
        neighbor,
        {(1, 1): UFMParameter(1.0, 1.0, 5.0)},
    )
    model.compute(state, None, [POTENTIAL_ENERGY])
    assert model.results

    neighbor.packet = (
        valid[0], valid[1],
        cp.asarray([[float("nan"), 0.0, 0.0]], dtype=cp.float64),
    )
    with pytest.raises(ValueError, match="offsets must be finite"):
        model.compute(state, None, [FORCES])
    assert not model.results
    assert model.state is None


@pytest.mark.parametrize(
    "packet_factory, message",
    [
        (lambda: (cp.zeros((1, 1), dtype=cp.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 3))),
         "one-dimensional integer"),
        (lambda: (cp.zeros(1, dtype=cp.float64),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 3))),
         "one-dimensional integer"),
        (lambda: (np.zeros(1, dtype=np.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 3))),
         "one-dimensional integer"),
        (lambda: (cp.zeros(2, dtype=cp.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((2, 3))),
         "identical shapes"),
        (lambda: (cp.zeros(1, dtype=cp.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 2))),
         r"shape \(edges, 3\)"),
        (lambda: (cp.zeros(1, dtype=cp.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 3), dtype=cp.float32)),
         "FP64"),
        (lambda: (cp.asarray([-1], dtype=cp.int32),
                  cp.zeros(1, dtype=cp.int32), cp.zeros((1, 3))),
         "outside the state atom range"),
    ],
)
def test_malformed_neighbor_packets_are_rejected(packet_factory, message):
    model = UFMForceModel(
        RawPacketNeighbor(packet_factory()),
        {(1, 1): UFMParameter(1.0, 1.0, 5.0)},
    )
    with pytest.raises(ValueError, match=message):
        evaluate(model, pair_state())
    assert not model.results
    assert model.state is None


def test_two_atom_energy_force_and_virial_match_analytic_expression():
    epsilon, sigma, distance = 2.3, 1.1, 1.2
    state = pair_state(distance)
    model = UFMForceModel(
        FixedHalfNeighbor([0], [1], [[0, 0, 0]]),
        {(1, 1): UFMParameter(epsilon, sigma, 5.0)},
    )
    result = evaluate(model, state)

    q = distance**2 / sigma**2
    energy = -epsilon * math.log(-math.expm1(-q))
    magnitude_over_r = 2 * epsilon / sigma**2 / math.expm1(q)
    pair_force = np.array([-distance * magnitude_over_r, 0, 0])
    expected_forces = np.stack((pair_force, -pair_force))
    expected_virial = np.outer(np.array([-distance, 0, 0]), pair_force)

    assert float(result[POTENTIAL_ENERGY]) == pytest.approx(energy, rel=1e-13)
    cp.testing.assert_allclose(result[FORCES], expected_forces, rtol=1e-13, atol=1e-13)
    cp.testing.assert_allclose(result[VIRIAL], expected_virial, rtol=1e-13, atol=1e-13)
    cp.testing.assert_allclose(result[FORCES].sum(axis=0), 0.0, atol=1e-14)


def test_force_is_negative_energy_gradient_and_virial_is_strain_derivative():
    parameter = UFMParameter(1.7, 1.3, 4.0)
    neighbor = FixedHalfNeighbor([0], [1], [[0, 0, 0]], cutoff=4.0)

    def energy(distance):
        model = UFMForceModel(neighbor, {(1, 1): parameter})
        return float(evaluate(model, pair_state(distance))[POTENTIAL_ENERGY])

    distance, delta = 1.4, 1e-5
    state = pair_state(distance)
    model = UFMForceModel(neighbor, {(1, 1): parameter})
    result = evaluate(model, state)
    derivative = (energy(distance + delta) - energy(distance - delta)) / (2 * delta)
    assert float(result[FORCES][1, 0]) == pytest.approx(-derivative, rel=2e-10)
    assert float(result[VIRIAL][0, 0]) == pytest.approx(-distance * derivative, rel=2e-10)


def test_cutoff_is_unshifted_and_outside_pair_is_zero():
    parameter = UFMParameter(2.0, 1.0, 2.0)
    inside = UFMForceModel(FixedHalfNeighbor([0], [1], [[0, 0, 0]], cutoff=2.0),
                           {(1, 1): parameter})
    expected = -2.0 * math.log(-math.expm1(-(1.999**2)))
    assert float(evaluate(inside, pair_state(1.999))[POTENTIAL_ENERGY]) == pytest.approx(expected)

    outside = UFMForceModel(FixedHalfNeighbor([], [], [], cutoff=2.0), {(1, 1): parameter})
    result = evaluate(outside, pair_state(2.001))
    assert float(result[POTENTIAL_ENERGY]) == 0.0
    assert not bool(cp.any(result[FORCES]))
    assert not bool(cp.any(result[VIRIAL]))


def test_shifted_cutoff_has_continuous_energy_and_unchanged_force():
    epsilon, sigma, cutoff, distance = 2.0, 1.0, 2.0, 1.999
    neighbor = FixedHalfNeighbor([0], [1], [[0, 0, 0]], cutoff=cutoff)
    raw = evaluate(UFMForceModel(neighbor, {(1, 1): UFMParameter(
        epsilon, sigma, cutoff)}), pair_state(distance))
    shifted = evaluate(UFMForceModel(neighbor, {(1, 1): UFMParameter(
        epsilon, sigma, cutoff, shifted=True)}), pair_state(distance))
    offset = -epsilon * math.log(-math.expm1(-(cutoff / sigma)**2))
    assert float(shifted[POTENTIAL_ENERGY]) == pytest.approx(
        float(raw[POTENTIAL_ENERGY]) - offset, rel=1e-13)
    cp.testing.assert_allclose(shifted[FORCES], raw[FORCES], rtol=1e-13)
    cp.testing.assert_allclose(shifted[VIRIAL], raw[VIRIAL], rtol=1e-13)
    assert float(shifted[POTENTIAL_ENERGY]) > 0.0
    assert float(shifted[POTENTIAL_ENERGY]) < offset * 0.01


def test_offsets_and_periodic_self_image_are_handled_once():
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[3, 4, 5], pbc=True)
    state = State().from_atoms(atoms)
    model = UFMForceModel(
        FixedHalfNeighbor([0], [0], [[3, 0, 0]], cutoff=3.5),
        {(1, 1): UFMParameter(1.0, 1.0, 3.5)},
    )
    result = evaluate(model, state)
    expected = -math.log(-math.expm1(-9.0))
    assert float(result[POTENTIAL_ENERGY]) == pytest.approx(expected)
    cp.testing.assert_array_equal(result[FORCES], cp.zeros((1, 3)))
    assert float(result[VIRIAL][0, 0]) > 0.0


def test_external_half_provider_rejects_nonperiodic_offsets_and_duplicate_images():
    state = pair_state()
    parameter = {(1, 1): UFMParameter(1.0, 1.0, 5.0)}
    bad_offset = UFMForceModel(
        FixedHalfNeighbor([0], [1], [[0.5, 0, 0]]), parameter)
    with pytest.raises(ValueError, match="periodic cell images"):
        evaluate(bad_offset, state)
    duplicate = UFMForceModel(
        FixedHalfNeighbor([0, 1], [1, 0], [[0, 0, 0], [0, 0, 0]]), parameter)
    with pytest.raises(ValueError, match="duplicate image edges"):
        evaluate(duplicate, state)
    rounded_duplicate = UFMForceModel(
        FixedHalfNeighbor([0, 0], [1, 1], [[0, 0, 0], [1e-14, 0, 0]]),
        parameter)
    with pytest.raises(ValueError, match="duplicate image edges"):
        evaluate(rounded_duplicate, state)


def test_explicit_h_he_pair_parameters_and_missing_pair_failure():
    state = pair_state(1.0, numbers=(1, 2))
    neighbor = FixedHalfNeighbor([0], [1], [[0, 0, 0]], cutoff=4.0)
    params = {
        (1, 1): UFMParameter(1.0, 1.0, 4.0),
        (1, 2): UFMParameter(2.0, 1.0, 4.0),
        (2, 2): UFMParameter(3.0, 1.0, 4.0),
    }
    result = evaluate(UFMForceModel(neighbor, params), state)
    assert float(result[POTENTIAL_ENERGY]) == pytest.approx(-2.0 * math.log(-math.expm1(-1.0)))

    params[(1, 2)] = UFMParameter(2.0, 1.0, 4.0, shifted=True)
    shifted = evaluate(UFMForceModel(neighbor, params), state)
    offset = -2.0 * math.log(-math.expm1(-16.0))
    assert float(shifted[POTENTIAL_ENERGY]) == pytest.approx(
        float(result[POTENTIAL_ENERGY]) - offset)
    cp.testing.assert_allclose(shifted[FORCES], result[FORCES])

    with pytest.raises(KeyError, match=r"\(1, 2\)"):
        evaluate(UFMForceModel(neighbor, {(1, 1): params[(1, 1)]}), state)


def test_overlap_is_rejected_instead_of_regularized():
    with pytest.raises(FloatingPointError, match="overlapping"):
        evaluate(
            UFMForceModel(FixedHalfNeighbor([0], [1], [[0, 0, 0]]),
                          {(1, 1): UFMParameter(1, 1, 5)}),
            pair_state(0.0),
        )


def test_real_half_neighbor_list_counts_each_pair_once_and_caches():
    atoms = Atoms("H3", positions=[[0, 0, 0], [1.1, 0, 0], [0, 1.3, 0]],
                  cell=[12, 12, 12], pbc=True)
    state = State().from_atoms(atoms)
    neighbor = VerletCudaNeighborList(3, 8, 3.0, skin=0.5, list_type="half")
    model = UFMForceModel(neighbor, {(1, 1): UFMParameter(1.2, 1.1, 3.0)})
    first = evaluate(model, state)
    saved = float(first[POTENTIAL_ENERGY])
    packet = neighbor.find_neighbor(state)
    assert packet[0].size == 3
    evaluate(model, state)
    assert float(model.results[POTENTIAL_ENERGY]) == saved
    assert neighbor.rebuild_count == 1
