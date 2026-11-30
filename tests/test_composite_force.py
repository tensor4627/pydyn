"""Linear physical-force composition and raw component result contracts."""
import cupy as cp
import pytest

from pydyn.forces.base import ForceModel
from pydyn.forces.composite import LinearCombinationForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class PacketModel(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = frozenset(("r",))
    cache_context_fields = frozenset()
    geometry_only = True

    def __init__(self, energy, force_scale, virial_scale):
        super().__init__()
        self.energy = energy
        self.force_scale = force_scale
        self.virial_scale = virial_scale
        self.calls = []
        self.invalidations = 0
        self.events = []

    def cache_parameter_key(self):
        return self.energy, self.force_scale, self.virial_scale

    def invalidate_results(self):
        self.invalidations += 1
        super().invalidate_results()

    def begin_batch(self):
        self.events.append("begin")

    def end_batch(self):
        self.events.append("end")

    def compute(self, state, context, properties=None):
        properties, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        self.calls.append(tuple(properties))
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = cp.asarray(self.energy, dtype=cp.float64)
        if FORCES in properties:
            self.results[FORCES] = cp.full_like(state.r, self.force_scale)
        if VIRIAL in properties:
            self.results[VIRIAL] = cp.eye(3) * self.virial_scale


class InvalidPacket(PacketModel):
    def __init__(self, property_name, replacement):
        super().__init__(2, 1, 1)
        self.property_name = property_name
        self.replacement = replacement

    def compute(self, state, context, properties=None):
        super().compute(state, context, properties)
        if self.property_name in self.results:
            replacement = self.replacement(state)
            self.results[self.property_name] = replacement


class ToggleFailure(PacketModel):
    def __init__(self, energy, force_scale, virial_scale):
        super().__init__(energy, force_scale, virial_scale)
        self.fail = False

    def compute(self, state, context, properties=None):
        if self.fail:
            raise RuntimeError("intentional provider failure")
        super().compute(state, context, properties)


def make_model(weight, first=None, second=None):
    first = first or PacketModel(10, 2, 3)
    second = second or PacketModel(40, -1, 7)
    mixed = LinearCombinationForceModel(
        {"target": first, "reference": second},
        {"target": 1 - weight, "reference": weight},
        retain_component_energy=True,
    )
    return mixed, first, second


@pytest.mark.parametrize("weight", [0.0, 0.3, 1.0])
def test_linear_energy_force_virial_and_unscaled_endpoints(mock_state, weight):
    mixed, target, reference = make_model(weight)
    mixed.compute(mock_state, None, [POTENTIAL_ENERGY, FORCES, VIRIAL])

    assert float(mixed.results[POTENTIAL_ENERGY]) == pytest.approx((1-weight)*10 + weight*40)
    cp.testing.assert_allclose(mixed.results[FORCES], (1-weight)*2 + weight*(-1))
    cp.testing.assert_allclose(mixed.results[VIRIAL], cp.eye(3)*((1-weight)*3 + weight*7))
    assert float(mixed.component_result("target", POTENTIAL_ENERGY)) == 10
    assert float(mixed.component_result("reference", POTENTIAL_ENERGY)) == 40
    assert target.calls and reference.calls


def test_force_only_request_still_retains_raw_component_energies(mock_state):
    mixed, target, reference = make_model(0.4)
    mixed.compute(mock_state, None, [FORCES])

    assert POTENTIAL_ENERGY in mixed.results
    assert float(mixed.component_result("target", POTENTIAL_ENERGY)) == 10
    assert float(mixed.component_result("reference", POTENTIAL_ENERGY)) == 40
    assert target.calls == [(POTENTIAL_ENERGY, FORCES)]
    assert reference.calls == [(POTENTIAL_ENERGY, FORCES)]


def test_duplicate_property_request_does_not_double_count(mock_state):
    mixed, _, _ = make_model(0.25)
    mixed.compute(mock_state, None, [FORCES, FORCES])
    cp.testing.assert_allclose(mixed.results[FORCES], 0.75 * 2 + 0.25 * -1)


def test_component_packets_are_unscaled_and_combined_arrays_are_owned(mock_state):
    mixed, target, _ = make_model(0.25)
    mixed.compute(mock_state, None, [FORCES])
    raw_energy = mixed.component_result("target", POTENTIAL_ENERGY)
    raw = mixed.component_result("target", FORCES)
    saved = raw.copy()
    mixed.results[FORCES][0, 0] = 999
    cp.testing.assert_array_equal(raw, saved)
    assert raw.data.ptr != target.results[FORCES].data.ptr
    assert raw_energy.data.ptr != target.results[POTENTIAL_ENERGY].data.ptr
    target.results[POTENTIAL_ENERGY][...] = -1
    assert float(raw_energy) == 10
    raw_energy[...] = -2
    assert float(mixed.results[POTENTIAL_ENERGY]) == pytest.approx(17.5)
    with pytest.raises(TypeError):
        mixed.component_results["target"][FORCES] = cp.zeros_like(raw)


def test_combination_consumes_borrowed_force_before_next_provider_reuses_it(mock_state):
    shared = cp.zeros_like(mock_state.r)

    class BorrowingModel(PacketModel):
        def compute(self, state, context, properties=None):
            super().compute(state, context, properties)
            if FORCES in self.results:
                shared[...] = self.force_scale
                self.results[FORCES] = shared

    first = BorrowingModel(10, 2, 3)
    second = BorrowingModel(40, -1, 7)
    mixed = LinearCombinationForceModel(
        {"first": first, "second": second}, {"first": 0.25, "second": 0.75})
    mixed.compute(mock_state, None, [FORCES])
    cp.testing.assert_allclose(mixed.results[FORCES], 0.25 * 2 + 0.75 * -1)
    cp.testing.assert_allclose(mixed.component_result("first", FORCES), 2)
    cp.testing.assert_allclose(mixed.component_result("second", FORCES), -1)
    cp.testing.assert_allclose(shared, -1)


def test_cache_hits_then_geometry_and_parameter_changes_recompute(mock_state):
    mixed, target, reference = make_model(0.3)
    mixed.compute(mock_state, None, [FORCES])
    mixed.compute(mock_state, None, [FORCES])
    assert len(target.calls) == len(reference.calls) == 1

    mock_state.r[0, 0] += 0.01
    mixed.compute(mock_state, None, [FORCES])
    assert len(target.calls) == len(reference.calls) == 2

    target.energy = 11
    mixed.compute(mock_state, None, [FORCES])
    assert len(target.calls) == 3
    assert float(mixed.component_result("target", POTENTIAL_ENERGY)) == 11


def test_fresh_recomputes_and_publishes_wrapper_cache(mock_state):
    mixed, target, reference = make_model(0.3)
    mixed.compute(mock_state, None, [FORCES])
    mixed.compute_fresh(mock_state, None, [FORCES])
    assert len(target.calls) == len(reference.calls) == 2
    mixed.compute(mock_state, None, [FORCES])
    assert len(target.calls) == len(reference.calls) == 2


def test_aliasing_a_provider_is_rejected():
    provider = PacketModel(5, 1, 2)
    with pytest.raises(ValueError, match="once|unique|duplicate"):
        LinearCombinationForceModel(
            {"first": provider, "same": provider},
            {"first": 0.4, "same": 0.6},
        )


def test_recursive_invalidation_and_batch_notify_each_provider_once(mock_state):
    first = PacketModel(5, 1, 2)
    second = PacketModel(6, 2, 3)
    mixed = LinearCombinationForceModel(
        {"first": first, "second": second},
        {"first": 0.4, "second": 0.6},
    )
    mixed.compute(mock_state, None, [FORCES])
    mixed.begin_batch()
    mixed.end_batch()
    before = (first.invalidations, second.invalidations)
    mixed.invalidate_results()
    assert first.events == ["begin", "end"]
    assert second.events == ["begin", "end"]
    assert first.invalidations == before[0] + 1
    assert second.invalidations == before[1] + 1
    assert not mixed.results and not mixed.component_results


def test_failure_clears_previous_wrapper_and_every_child_then_allows_retry(mock_state):
    first = ToggleFailure(10, 2, 3)
    second = PacketModel(40, -1, 7)
    mixed, _, _ = make_model(0.5, first=first, second=second)
    mixed.compute(mock_state, None, [FORCES])
    assert mixed.results and first.results and second.results

    first.fail = True
    with pytest.raises(RuntimeError, match="intentional provider failure"):
        mixed.compute_fresh(mock_state, None, [FORCES])
    assert not mixed.results and not mixed.component_results
    assert mixed.state is None
    assert not first.results and first.state is None
    assert not second.results and second.state is None

    first.fail = False
    mixed.compute(mock_state, None, [FORCES])
    assert mixed.results and mixed.component_results


@pytest.mark.parametrize(
    "property_name, replacement",
    [
        (POTENTIAL_ENERGY, lambda state: cp.zeros(1, dtype=cp.float64)),
        (FORCES, lambda state: cp.zeros((state.N, 2), dtype=cp.float64)),
        (VIRIAL, lambda state: cp.zeros((2, 3), dtype=cp.float64)),
        (FORCES, lambda state: cp.zeros((state.N, 3), dtype=cp.float32)),
        (POTENTIAL_ENERGY, lambda state: cp.asarray(float("inf"), dtype=cp.float64)),
        (VIRIAL, lambda state: cp.full((3, 3), cp.nan, dtype=cp.float64)),
    ],
)
def test_invalid_component_packets_fail_atomically(mock_state, property_name, replacement):
    invalid = InvalidPacket(property_name, replacement)
    valid = PacketModel(4, 1, 2)
    mixed, _, _ = make_model(0.5, first=valid, second=invalid)
    with pytest.raises(ValueError, match="finite FP64 CuPy array"):
        mixed.compute(mock_state, None, [POTENTIAL_ENERGY, FORCES, VIRIAL])
    assert not mixed.results and not mixed.component_results
    assert mixed.state is None
    assert not valid.results and valid.state is None
    assert not invalid.results and invalid.state is None


def test_constructor_rejects_mismatched_or_invalid_weights():
    provider = PacketModel(1, 1, 1)
    with pytest.raises(ValueError, match="exactly"):
        LinearCombinationForceModel({"a": provider}, {"b": 1})
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="finite"):
            LinearCombinationForceModel({"a": provider}, {"a": value})


def test_combination_rejects_overflow_from_finite_components(mock_state):
    first = PacketModel(1e308, 1, 1)
    second = PacketModel(1e308, 1, 1)
    mixed = LinearCombinationForceModel(
        {"first": first, "second": second}, {"first": 2.0, "second": 2.0})
    with pytest.raises(ValueError, match="linear combination.*potential_energy"):
        mixed.compute(mock_state, None, [POTENTIAL_ENERGY])
    assert not mixed.results and not mixed.component_results


def test_constructor_rejects_malformed_dependency_declarations():
    provider = PacketModel(1, 1, 1)
    provider.cache_state_fields = "r"
    with pytest.raises(TypeError, match="cache_state_fields"):
        LinearCombinationForceModel({"a": provider}, {"a": 1.0})


def test_default_weights_sum_three_components_without_extra_energy(mock_state):
    providers = {name: PacketModel(energy, force, virial) for name, energy, force, virial
                 in (("base", 10, 2, 3), ("delta", 4, -1, 2), ("dispersion", 6, 5, 7))}
    mixed = LinearCombinationForceModel(providers)
    mixed.compute(mock_state, None, [FORCES])
    cp.testing.assert_allclose(mixed.results[FORCES], 6)
    assert POTENTIAL_ENERGY not in mixed.results
    assert all(provider.calls == [(FORCES,)] for provider in providers.values())
    assert dict(mixed.weights) == {name: 1.0 for name in providers}


def test_weight_update_is_atomic_and_invalidates_child_packets(mock_state):
    first, second = PacketModel(10, 2, 3), PacketModel(40, -1, 7)
    mixed = LinearCombinationForceModel({"base": first, "delta": second})
    mixed.compute(mock_state, None, [FORCES])
    old_key = mixed.cache_parameter_key()
    old_packet = mixed.results[FORCES].copy()
    with pytest.raises(ValueError, match="finite"):
        mixed.set_weights({"base": 3, "delta": float("nan")})
    assert mixed.cache_parameter_key() == old_key
    cp.testing.assert_array_equal(mixed.results[FORCES], old_packet)
    before = (first.invalidations, second.invalidations)
    mixed.set_weights({"base": 2, "delta": -0.5})
    assert first.invalidations == before[0] + 1
    assert second.invalidations == before[1] + 1
    assert not mixed.results and not mixed.component_results and mixed.state is None
    assert not first.results and not second.results
    mixed.compute(mock_state, None, [FORCES])
    cp.testing.assert_allclose(mixed.results[FORCES], 4.5)
    assert first.calls == second.calls == [(FORCES,), (FORCES,)]
    with pytest.raises(TypeError):
        mixed.weights["base"] = 4


def test_force_only_components_and_single_component_are_supported(mock_state):
    provider = PacketModel(10, 2, 3)
    provider.implemented_properties = [FORCES]
    mixed = LinearCombinationForceModel({"base": provider})
    assert mixed.implemented_properties == [FORCES]
    mixed.compute(mock_state, None)
    cp.testing.assert_allclose(mixed.results[FORCES], 2)
    with pytest.raises(ValueError, match="unsupported"):
        mixed.compute(mock_state, None, [POTENTIAL_ENERGY])
    with pytest.raises(ValueError, match="retain potential energy"):
        LinearCombinationForceModel({"base": provider}, retain_component_energy=True)


def test_weight_updates_refresh_optimized_verlet_saved_forces(mock_state, mock_context):
    from pydyn.constants import Constants
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.dynamics.ensembles.optimized_verlet import OptimizedVelocityVerlet

    mixed = LinearCombinationForceModel({"base": PacketModel(1, 2, 0)})
    ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(mixed))
    dt = 0.001
    ensemble.step(mock_state, mock_context, dt)
    mixed.set_weights({"base": 3})
    ensemble.step(mock_state, mock_context, dt)
    cp.testing.assert_allclose(mock_state.p, (2 + 6) * dt * Constants.e_to_mv2,
                               rtol=1e-14, atol=1e-14)


def test_reentrant_weight_update_fails_without_publishing_partial_packet(mock_state):
    class UpdatingProvider(PacketModel):
        def compute(self, state, context, properties=None):
            self.owner.set_weights({"base": 2})

    provider = UpdatingProvider(1, 2, 3)
    mixed = LinearCombinationForceModel({"base": provider})
    provider.owner = mixed
    with pytest.raises(RuntimeError, match="during force evaluation"):
        mixed.compute(mock_state, None, [FORCES])
    assert dict(mixed.weights) == {"base": 1}
    assert not mixed.results and not mixed.component_results


def test_failed_child_invalidation_does_not_publish_new_weights(mock_state):
    class FailingInvalidation(PacketModel):
        fail = False
        def invalidate_results(self):
            super().invalidate_results()
            if self.fail:
                raise RuntimeError("invalidation failed")

    provider = FailingInvalidation(1, 2, 3)
    mixed = LinearCombinationForceModel({"base": provider})
    mixed.compute(mock_state, None, [FORCES])
    provider.fail = True
    with pytest.raises(RuntimeError, match="invalidation failed"):
        mixed.set_weights({"base": 2})
    assert dict(mixed.weights) == {"base": 1}
    assert not mixed.results and not mixed.component_results and not provider.results
