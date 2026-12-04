"""Real CUDA checks for arbitrary force/bias composition and commit clocks."""
import cupy as cp
import pytest
import torch

from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL
from pygas.pydyn import PyGASForceModel
from pygas.runtime import SamplingConfig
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
def test_prepared_composition_and_exact_restart(mode, ensemble, tmp_path):
    from pygas.pydyn import save_checkpoint, load_checkpoint
    model, config = model_for(mode), fixture_config(mode)
    reference, _, _ = make_sim(model, config, ensemble)
    sim, bias, _ = make_sim(model, config, ensemble)
    sim.prepare()
    reference.run(6)
    sim.run(3)
    path = save_checkpoint(sim, tmp_path / 'pair.pt', physical_id=PHYSICAL_ID)
    sim.run(3)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(reference.state, name))
    resumed, next_bias, _ = make_sim(model, config, ensemble)
    load_checkpoint(resumed, path, physical_id=PHYSICAL_ID)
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


@pytest.mark.parametrize('backend', ['auto', 'device'])
def test_observer_failure_locks_external_sampling_after_commit(backend):
    sim, bias, _ = make_sim(PairMetaD(), fixture_config('metad'))
    observed = []

    def fail(driver):
        observed.append(driver.step_count)
        assert bias.runtime.last_step == driver.step_count
        raise ValueError('observer failed')

    sim.attach(fail, interval=3)
    assert sim.prepare(backend=backend)['execution_type'] != 'resident'
    with pytest.raises(ValueError, match='observer failed'):
        sim.run(7)
    assert bias.runtime.last_step == sim.step_count == 3
    assert bias.runtime.model_calls == 4
    with pytest.raises(RuntimeError, match='fresh checkpoint'):
        sim.run(1)
    assert observed == [3]


def test_force_only_physical_provider_still_runs_nve():
    class ForceOnly(HarmonicPair):
        implemented_properties = [FORCES]

    sim, bias, _ = make_sim(PairUmbrella(), fixture_config('static'))
    evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(
        {'physical': ForceOnly(), 'bias': bias}))
    assert evaluator.registry.default_model.implemented_properties == [FORCES]
    replace_evaluator(sim, evaluator)
    sim.run(3)
    assert sim.step_count == bias.runtime.last_step == 3
    assert bias.runtime.model_calls == 4
    with pytest.raises(ValueError, match='cannot provide required properties'):
        evaluator.validate_properties([POTENTIAL_ENERGY])


def test_multiple_bias_histories_survive_common_component_checkpoint(tmp_path):
    from pygas.pydyn import save_checkpoint, load_checkpoint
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
    path = save_checkpoint(sim, tmp_path / 'pair.pt', physical_id=PHYSICAL_ID)
    sim.run(4)
    resumed, next_first, next_second = make()
    load_checkpoint(resumed, path, physical_id=PHYSICAL_ID)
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
        load_checkpoint(different, path, physical_id=PHYSICAL_ID)
    assert other.runtime.last_step == -1
