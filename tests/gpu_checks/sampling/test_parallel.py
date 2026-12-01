"""Independent sampling histories on a shared physical NEP batch."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn import SimulationContext
from pydyn.dynamics import NVTNoseHoover, ParallelSimulation, Simulation
from pydyn.forces import ForceEvaluator, NEPBatch, NEPForceModel
from pydyn.neighbors import SharedNeighborList, VerletCudaNeighborList
from pydyn.sampling import (
    BiasedForceEvaluator, PyGASForceModel, SamplingConfig, load_checkpoint, save_checkpoint,
)
from tests.test_parallel import make_states

from .models import PairMetaD, PairUmbrella


MODES = ('static', 'metad', 'wtmetad')


class WindowUmbrella(PairUmbrella):
    def __init__(self, center):
        super().__init__()
        self.center = center

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        cv = self.distance(pos, cell, side_array)
        return 0.1 * (cv - self.center).square().sum() + 0 * (pos.sum() + cell.sum()), cv.detach()


@pytest.fixture
def artifacts():
    model, library = os.getenv('PYDYN_NEP_MODEL'), os.getenv('PYDYN_NEP_LIBRARY')
    if not model or not library:
        pytest.skip('Set PYDYN_NEP_MODEL and PYDYN_NEP_LIBRARY to real GaN artifacts')
    return model, library


def _procedure(mode, center):
    return WindowUmbrella(center) if mode == 'static' else PairMetaD(mode == 'wtmetad')


def _setup(mode, artifacts, *, batched, log_dir=None, backend=None):
    path, lib = artifacts
    states = make_states()
    batch = NEPBatch(path, states, library=lib) if batched else None
    models = batch.models if batched else tuple(
        NEPForceModel(path, library=lib, neighbor_backend='pydyn') for _ in states)
    sims, biases = [], []
    for index, (state, physical) in enumerate(zip(states, models)):
        config = SamplingConfig(
            mode, tuple(map(int, cp.asnumpy(state.atomic_number))), 1, 3., 64,
            history_capacity=32, deposit_interval=None if mode == 'static' else 2,
        )
        neighbors = VerletCudaNeighborList(state.N, 64, 3., skin=.3)
        bias = PyGASForceModel(_procedure(mode, 1.8 + .2 * index), config, neighbors,
                              log_dir=None if log_dir is None else log_dir / str(index), backend=backend)
        SharedNeighborList.bind({'physical': physical, 'bias': bias}, skin=.3)
        evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
        context = SimulationContext(target_temp=280. + 20 * index, constraints=[])
        sims.append(Simulation(state, context, .001, [], NVTNoseHoover(.1, evaluator), hooks=[bias]))
        biases.append(bias)
    return sims, biases, batch


def _compare(sim, bias, ref, ref_bias):
    assert sim.step_count == ref.step_count == bias.runtime.last_step == ref_bias.runtime.last_step == 6
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(sim.state, name), getattr(ref.state, name), rtol=0, atol=1e-9)
    for name, ext in sim.state.iter_extensions():
        other = ref.state.get_extension(name)
        for field, value in vars(ext).items():
            if isinstance(value, cp.ndarray):
                cp.testing.assert_allclose(value, getattr(other, field), rtol=0, atol=1e-9)
    for lhs, rhs in ((bias.runtime.state, ref_bias.runtime.state),
                     (bias.runtime.current, ref_bias.runtime.current)):
        for key in lhs:
            torch.testing.assert_close(lhs[key], rhs[key], rtol=0, atol=1e-9)


@pytest.mark.parametrize('mode,backend', [(mode, 'torchscript') for mode in MODES] + [('wtmetad', 'eager')])
def test_parallel_bias_matches_independent_and_restores(mode, backend, artifacts, tmp_path):
    sims, biases, batch = _setup(mode, artifacts, batched=True, log_dir=tmp_path / 'first', backend=backend)
    refs, ref_biases, _ = _setup(mode, artifacts, batched=False, backend=backend)
    if backend == 'eager':
        report = refs[0].prepare(backend='device')
        assert report['execution_type'] != 'resident', report
        assert any('Eager pyGAS uses Python evaluation' in reason for reason in report['fallbacks']), report
        refs[0].prepare(optimize=False)
    events = []
    for index, (sim, bias) in enumerate(zip(sims, biases)):
        sim.attach(lambda current, i=index, b=bias: events.append(
            (i, current.step_count, b.runtime.last_step)), interval=2)
    group = ParallelSimulation(sims, batch)
    group.run(3)
    checkpoints = [save_checkpoint(sim, bias, tmp_path / f'replica-{i}.json', physical_id='same-nep')
                   for i, (sim, bias) in enumerate(zip(sims, biases))]
    group.run(3)
    for ref in refs:
        ref.run(6)

    assert batch.evaluation_count == 7
    assert all(sim._execution_plan is None for sim in sims)
    assert all(bias.runtime.backend == backend for bias in biases + ref_biases)
    assert events == [(i, step, step) for step in (2, 4, 6) for i in range(2)]
    assert biases[0].runtime.state['cv_traj'].data_ptr() != biases[1].runtime.state['cv_traj'].data_ptr()
    for index, (sim, bias, ref, ref_bias, physical) in enumerate(
            zip(sims, biases, refs, ref_biases, batch.models)):
        _compare(sim, bias, ref, ref_bias)
        assert bias.runtime.model_calls == 7
        assert bias.runtime.state['saved_cv_nums'].item() == (0 if mode == 'static' else 3)
        log_dir = tmp_path / 'first' / str(index)
        assert np.loadtxt(log_dir / 'GASCVsteps.txt').tolist() == list(range(7))
        hills = log_dir / 'GASGaussian.txt'
        if mode == 'static':
            assert not hills.exists()
        else:
            assert np.loadtxt(hills).shape == (3, 2)
        saved = {key: value.copy() for key, value in physical.results.items()}
        combined = sim.ensemble.force_evaluator.compute(sim.state, sim.conditions, list(saved))
        for key, value in saved.items():
            cp.testing.assert_array_equal(physical.results[key], value)
            cp.testing.assert_array_equal(combined[key], value + bias.results[key])
    assert batch.evaluation_count == 7

    resumed, next_biases, next_batch = _setup(mode, artifacts, batched=True, log_dir=tmp_path / 'resumed', backend=backend)
    for sim, bias, checkpoint in zip(resumed, next_biases, checkpoints):
        load_checkpoint(sim, bias, checkpoint, physical_id='same-nep')
    next_batch.rebind([sim.state for sim in resumed])
    ParallelSimulation(resumed, next_batch).run(3)
    assert next_batch.evaluation_count == 4
    for i, (sim, bias, ref, ref_bias) in enumerate(zip(resumed, next_biases, sims, biases)):
        _compare(sim, bias, ref, ref_bias)
        assert np.loadtxt(tmp_path / 'resumed' / str(i) / 'GASCVsteps.txt').tolist() == [4, 5, 6]


def test_parallel_sampling_validates_hook_ownership_and_frozen_route(artifacts):
    sims, biases, batch = _setup('static', artifacts, batched=True)
    sims[0].hooks.clear()
    with pytest.raises(ValueError, match='hook exactly once'):
        ParallelSimulation(sims, batch)
    sims[0].hooks.append(biases[0])
    runtime = biases[1].runtime
    biases[1].runtime = biases[0].runtime
    with pytest.raises(ValueError, match='independent sampling hooks and runtimes'):
        ParallelSimulation(sims, batch)
    biases[1].runtime = runtime
    group = ParallelSimulation(sims, batch)
    sims[0].ensemble.force_evaluator.base = ForceEvaluator.from_model(batch.models[0])
    with pytest.raises(RuntimeError, match='evaluator routes changed'):
        group.step()
    assert all(sim.step_count == 0 and not sim._initialized for sim in sims)
    assert batch.evaluation_count == 0


@pytest.mark.parametrize('mode', MODES)
def test_parallel_runner_uses_original_saved_artifacts(mode, artifacts, tmp_path):
    from ase.io import write
    from pydyn.sampling.base.artifact import export_model_bundle, representative_inputs_from_atoms

    model, library = artifacts
    atoms = make_states()[0].to_atoms()
    structure = tmp_path / 'atoms.extxyz'
    write(structure, atoms)
    procedure = _procedure(mode, 1.8).double().cuda().eval()
    inputs = representative_inputs_from_atoms(procedure, atoms, route='bias',
        neighbor_rc=3., history_capacity=32, opes_capacity=8, device='cuda')
    bundle = export_model_bundle(procedure, inputs, tmp_path / 'artifact', route='bias',
        formats=('torchscript',), deployment_backend='torchscript',
        neighbor_rc=3., max_neighbors=64, build_source=__file__,
        structure=structure, scientific_metadata={'atomic_numbers': list(map(int, atoms.numbers)),
            'sampling_mode': mode, 'engineering_fixture': True,
            'cv_components': [{'name': 'mean_neighbor_distance', 'unit': 'angstrom',
                'level': 'structure', 'shape': [1], 'reducer': 'mean_directed_edges', 'periodic': False}]})
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / 'run'
    command = [sys.executable, str(root / 'examples/nep_parallel.py'),
        '--structure', str(structure), '--model', model, '--library', library,
        '--output', str(output), '--replicas', '2', '--steps', '3', '--dt', '.001',
        '--temperatures', '300', '--ensemble', 'nhc', '--t-tau', '.1',
        '--mode', mode, '--bias-artifact', str(bundle.manifest), '--cv-size', '1',
        '--bias-cutoff', '3', '--max-neighbors', '64', '--history-capacity', '32']
    if mode != 'static':
        command.extend(['--deposit-interval', '2'])
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((output / 'run.json').read_text())
    assert receipt['mode'] == mode and receipt['independent_histories']
    assert receipt['step_counts'] == [3, 3]
    assert receipt['native_evaluations'] == 4
    for index in range(2):
        directory = output / f'replica-{index}'
        assert (directory / 'final.extxyz').is_file()
        assert json.loads((directory / 'checkpoint.json').read_text())['step'] == 3
        assert np.loadtxt(directory / 'GASCVsteps.txt').tolist() == [0, 1, 2, 3]
