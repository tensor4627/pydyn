"""Shared checked inputs versus the strict adapter, with real Torch/CuPy."""
import cupy as cp
import pytest
import torch

from pydyn.neighbors import SharedNeighborList
from pydyn.sampling import save_checkpoint, load_checkpoint
from .engine import make_sim, ENSEMBLES, PHYSICAL_ID
from .models import MODES, fixture_config
from .test_native import model_for


def make(mode, ensemble='nve', debug=False):
    sim, bias, physical = make_sim(model_for(mode), fixture_config(mode), ensemble)
    bias.debug_neighbor_checks = debug
    SharedNeighborList.bind({'sampling': bias})
    return sim, bias, physical


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('ensemble', ENSEMBLES)
@pytest.mark.parametrize('pair_mode', ['candidate', 'filtered'])
def test_checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path, pair_mode):
    from tools._sampling_pairs_reference import pair_path
    with pair_path(pair_mode):
        _checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path)


def _checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path):
    fast, bias, _ = make(mode, ensemble)
    strict, reference_bias, _ = make(mode, ensemble, debug=True)
    fast.run(4); strict.run(4)
    assert bias._checked_inputs and not reference_bias._checked_inputs
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(fast.state, name), getattr(strict.state, name))
    for name in bias.runtime.current:
        torch.testing.assert_close(bias.runtime.current[name], reference_bias.runtime.current[name], rtol=0, atol=0)
    path = save_checkpoint(fast, bias, tmp_path/'checkpoint.json', physical_id=PHYSICAL_ID)
    fast.run(2)
    resumed, second, _ = make(mode, ensemble)
    load_checkpoint(resumed, second, path, physical_id=PHYSICAL_ID)
    resumed.run(2)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(fast.state, name), getattr(resumed.state, name))
    for descriptor, ext in fast.state.iter_extensions():
        other = resumed.state.get_extension(descriptor)
        for key, value in vars(ext).items():
            if isinstance(value, cp.ndarray):
                cp.testing.assert_array_equal(value, getattr(other, key))
    for name in bias.runtime.state:
        torch.testing.assert_close(bias.runtime.state[name], second.runtime.state[name], rtol=0, atol=0)


def test_shared_inputs_avoid_species_download_and_sort(monkeypatch):
    sim, bias, _ = make('static')
    original = cp.asnumpy
    def download(value, *args, **kwargs):
        assert value is not sim.state.atomic_number, 'species downloaded again'
        return original(value, *args, **kwargs)
    def no_sort(*args, **kwargs):
        raise AssertionError('trusted sorted edges sorted again')
    monkeypatch.setattr(cp, 'asnumpy', download)
    monkeypatch.setattr(torch, 'argsort', no_sort)
    sim.run(3)
    sim.state.atomic_number[0] = 7
    with pytest.raises(ValueError, match='species'):
        bias._inputs(sim.state)


@pytest.mark.parametrize('failure', ['cell', 'pbc', 'nonfinite'])
def test_shared_inputs_still_reject_geometry_changes(failure):
    sim, bias, _ = make('static')
    bias._inputs(sim.state)
    if failure == 'cell':
        sim.state.box *= .1
    elif failure == 'pbc':
        sim.state.pbc[0] = False
    else:
        sim.state.r[0, 0] = cp.nan
    with pytest.raises(ValueError):
        bias._inputs(sim.state)


def test_unknown_provider_and_public_runtime_remain_checked():
    sim, bias, _ = make('static')
    view = bias.neighbor_list
    class Opaque:
        cutoff = view.cutoff
        # A similarly named method must not be accepted as a trust certificate.
        def find_minimum_pairs(self, state):
            raise AssertionError('opaque provider trusted')
        def find_neighbor(self, state):
            i, j, offsets = view.find_neighbor(state)
            return cp.concatenate((i, i)), cp.concatenate((j, j)), cp.concatenate((offsets, offsets))
    bias.neighbor_list = Opaque()
    with pytest.raises(ValueError, match='Duplicate'):
        bias._inputs(sim.state)
    bias.neighbor_list = view
    pos, cell, pairs = bias._inputs(sim.state)
    invalid = pairs.clone(); invalid[0, 0] = 100
    with pytest.raises(ValueError, match='bounds'):
        bias.runtime.evaluate(pos, cell, invalid, step=0)
