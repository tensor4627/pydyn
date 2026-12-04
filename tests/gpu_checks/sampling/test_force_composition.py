"""Real CUDA checks for arbitrary force/bias composition and commit clocks."""
import cupy as cp
import pytest
import torch

from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL
from pydyn.bias import PyGASForceModel, SamplingConfig
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from .engine import make_sim, HarmonicPair, ENSEMBLES, PHYSICAL_ID
from .models import PairCV, PairUmbrella, PairMetaD, PairOPES, fixture_config, MODES


def model_for(mode):
    return {'cvonly': PairCV, 'static': PairUmbrella, 'opes': PairOPES}.get(
        mode, lambda: PairMetaD(mode == 'wtmetad'))()


def replace_evaluator(sim, evaluator):
    old = sim.ensemble.force_evaluator
    sim.ensemble.force_evaluator = evaluator
    for op, _ in sim.ensemble.op_list:
        if getattr(op, 'force_evaluator', None) is old:
            op.force_evaluator = evaluator


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('ensemble', ENSEMBLES)
def test_canonical_composition_matches_legacy_and_exact_restart(mode, ensemble, tmp_path):
    from pydyn.bias import save_checkpoint, load_checkpoint
    model, config = model_for(mode), fixture_config(mode)
    reference, _, _ = make_sim(model, config, ensemble)
    sim, bias, physical = make_sim(model, config, ensemble)
    replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'bias': bias})))
    reference.run(6)
    sim.run(3)
    path = save_checkpoint(sim, bias, tmp_path / 'pair.json', physical_id=PHYSICAL_ID)
    sim.run(3)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(reference.state, name))
    resumed, next_bias, next_physical = make_sim(model, config, ensemble)
    replace_evaluator(resumed, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': next_physical, 'bias': next_bias})))
    load_checkpoint(resumed, next_bias, path, physical_id=PHYSICAL_ID)
    resumed.run(3)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(resumed.state, name), getattr(sim.state, name))
    assert bias.runtime.model_calls == 7 and next_bias.runtime.model_calls == 3
    for name in bias.runtime.state:
        torch.testing.assert_close(next_bias.runtime.state[name], bias.runtime.state[name], rtol=0, atol=0)


def test_three_providers_signed_weights_and_invalidation_do_not_commit_history():
    sim, bias, physical = make_sim(PairMetaD(), fixture_config('metad'))
    second = HarmonicPair()
    combined = LinearCombinationForceModel(
        {'first': physical, 'second': second, 'bias': bias},
        {'first': 0.3, 'second': 0.7, 'bias': -2.0})
    evaluator = ForceEvaluator.from_model(combined)
    replace_evaluator(sim, evaluator)
    sim.run(4)
    calls, revision = bias.runtime.model_calls, bias.runtime.revision
    history = {key: value.clone() for key, value in bias.runtime.state.items()}
    for _ in range(2):
        sim.invalidate_caches()
        for name in (POTENTIAL_ENERGY, FORCES, VIRIAL):
            result = evaluator.compute(sim.state, sim.conditions, [name])[name]
            expected = 0.3 * physical.results[name] + 0.7 * second.results[name] - 2 * bias.results[name]
            cp.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
    assert bias.runtime.model_calls == calls and bias.runtime.revision == revision
    for name in history:
        torch.testing.assert_close(bias.runtime.state[name], history[name], rtol=0, atol=0)


def test_two_bias_providers_commit_independent_histories_once():
    config = fixture_config('metad')
    sim, first, physical = make_sim(PairMetaD(), config)
    second = PyGASForceModel(PairMetaD(True), config, CudaNeighborList(2, 8, 3.0))
    sim.hooks.append(second)
    replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'metad': first, 'wtmetad': second})))
    sim.run(4)
    assert first.runtime.model_calls == second.runtime.model_calls == 5
    assert first.runtime.last_step == second.runtime.last_step == sim.step_count == 4
    assert first.runtime.state['saved_cv_nums'].item() == second.runtime.state['saved_cv_nums'].item() == 2
    assert first.runtime.state['cv_traj'].data_ptr() != second.runtime.state['cv_traj'].data_ptr()


# Reuse the real shared-neighbor GaN/NEP fixture, never a mocked provider.
from .test_resident_execution import factory, compare


def test_canonical_nep_bias_retains_resident_execution(factory):
    reference, current = factory(), factory()
    sim, bias, physical = current
    replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'bias': bias})))
    reference[0].initialize()
    sim.initialize()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    assert sim._execution_plan.resident_execution.binding.base.registry.default_model is physical
    def forbidden():
        raise AssertionError('Canonical composition entered the Python step loop')
    sim.step = forbidden
    reference[0].run(3)
    sim.run(1)
    sim.run(2)
    compare(reference, current)


def test_legacy_nonunit_weights_cannot_use_unit_weight_native_binding(factory):
    reference, current = factory(), factory()
    sim, bias, physical = reference
    replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'bias': bias}, {'physical': 1.0, 'bias': 2.0})))
    current[0].ensemble.force_evaluator.registry.default_model.set_weights(
        {'physical': 1.0, 'bias': 2.0})
    report = current[0].prepare(backend='device')
    assert report['execution_type'] != 'resident', report
    reference[0].run(2)
    current[0].run(2)
    compare(reference, current)


def test_legacy_force_only_physical_registry_still_runs_nve():
    from pydyn.bias import BiasedForceEvaluator
    class ForceOnly(HarmonicPair):
        implemented_properties = [FORCES]

    sim, bias, _ = make_sim(PairUmbrella(), fixture_config('static'))
    evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(ForceOnly()), bias)
    assert evaluator.registry.default_model.implemented_properties == [FORCES]
    replace_evaluator(sim, evaluator)
    sim.run(3)
    assert sim.step_count == bias.runtime.last_step == 3
    assert bias.runtime.model_calls == 4
    with pytest.raises(ValueError, match='cannot provide required properties'):
        evaluator.validate_properties([POTENTIAL_ENERGY])


def test_multiple_bias_histories_survive_common_component_checkpoint(tmp_path):
    from pydyn.bias import save_checkpoint, load_checkpoint
    def make():
        sim, first, physical = make_sim(PairMetaD(), fixture_config('metad'), 'npt')
        second = PyGASForceModel(PairMetaD(True), fixture_config('wtmetad'), CudaNeighborList(2, 8, 3.0))
        sim.hooks.append(second)
        replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
            {'physical': physical, 'metad': first, 'wtmetad': second},
            {'physical': 1., 'metad': 0.5, 'wtmetad': -0.2})))
        return sim, first, second
    sim, first, second = make()
    sim.run(3)
    path = save_checkpoint(sim, first, tmp_path / 'pair.json', physical_id=PHYSICAL_ID)
    sim.run(4)
    resumed, next_first, next_second = make()
    load_checkpoint(resumed, next_first, path, physical_id=PHYSICAL_ID)
    resumed.run(4)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(resumed.state, name))
    for old, new in ((first, next_first), (second, next_second)):
        assert new.runtime.model_calls == 4
        for name in old.runtime.state:
            torch.testing.assert_close(old.runtime.state[name], new.runtime.state[name], rtol=0, atol=0)
    different, other, _ = make()
    different.ensemble.force_evaluator.registry.default_model.set_weights(
        {'physical': 1., 'metad': 0.6, 'wtmetad': -0.2})
    with pytest.raises(ValueError, match='potential.*mismatch'):
        load_checkpoint(different, other, path, physical_id=PHYSICAL_ID)
    assert other.runtime.last_step == -1


def test_old_sampling_import_preserves_real_torch_module_and_class_identity():
    import importlib
    old = importlib.import_module('pydyn.sampling.integrations.pydyn')
    current = importlib.import_module('pydyn.bias.integrations.pydyn')
    assert old is current and old.PyGASForceModel is PyGASForceModel
    assert current.__spec__.name == 'pydyn.bias.integrations.pydyn'
    assert importlib.import_module('pydyn.sampling.base') is importlib.import_module('pydyn.bias.base')


def test_original_single_bias_checkpoint_format_remains_readable(tmp_path):
    import hashlib
    import json
    from pydyn.bias import save_checkpoint, load_checkpoint
    sim, bias, _ = make_sim(PairMetaD(), fixture_config('metad'), 'npt')
    sim.run(3)
    path = save_checkpoint(sim, bias, tmp_path / 'pair.json', physical_id=PHYSICAL_ID)
    manifest = json.loads(path.read_text())
    md_path = path.parent / manifest['files']['md']['path']
    md = torch.load(md_path, map_location='cpu', weights_only=True)
    del md['components']
    del md['signature']['force_routes']
    torch.save(md, md_path)
    manifest['files']['md']['sha256'] = hashlib.sha256(md_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    sim.run(3)
    resumed, other, _ = make_sim(PairMetaD(), fixture_config('metad'), 'npt')
    load_checkpoint(resumed, other, path, physical_id=PHYSICAL_ID)
    resumed.run(3)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(resumed.state, name))
    assert other.runtime.model_calls == 3
    wrong, wrong_bias, _ = make_sim(PairMetaD(), fixture_config('metad'), 'npt')
    wrong.ensemble.force_evaluator.registry.default_model.set_weights({'physical': 1., 'bias': 2.})
    with pytest.raises(ValueError, match='unit composition weights'):
        load_checkpoint(wrong, wrong_bias, path, physical_id=PHYSICAL_ID)


def test_canonical_error_callback_override_is_checked_and_frozen(factory):
    sim, bias, physical = factory()
    replace_evaluator(sim, ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': physical, 'bias': bias})))
    original = bias.on_error
    def error(driver, exception):
        original(driver, exception)
    bias.on_error = error
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    bias.on_error = original
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(1)
    assert sim.step_count == 0
