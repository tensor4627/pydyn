"""Optional user-model NEP pairs parity and MetaD restart across ensembles.

Set PYDYN_PAIRS_MODEL, PYDYN_PAIRS_LIBRARY and PYDYN_PAIRS_STRUCTURE. The
structure must support the engineering 3 A mean-distance CV (cell heights >6 A).
This is interface/regression validation, not a production scientific protocol.
"""
import os
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
import torch
from ase.io import read
from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import Simulation, VelocityVerlet, MTTKNPT
from pydyn.dynamics.ensembles.nvt import NVTNoseHoover
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.sampling import SamplingConfig, PyGASForceModel, BiasedForceEvaluator, save_checkpoint, load_checkpoint
from tools._sampling_pairs_reference import pair_path
from tools._neighbor_sort_reference import candidate_sort_path
from tools._sampling_outputs_reference import output_path
from tools._npt_coefficients_reference import coefficient_path
from tools._geometry_reduction_reference import reduction_path
from tools._thermostat_kinetic_reference import kinetic_path
from tools._npt_drive_reference import drive_path
from tools._cell_prepare_reference import preparation_path
from tools._cell_capture_reference import search_path
from tools._output_handoff_reference import handoff_path
from tools._work_gradient_reference import gradient_path
from tools._cell_bin_reference import bin_order_path
from tools._pair_compaction_reference import compaction_path
from tools._sampling_geometry_reference import geometry_path
from .models import PairMetaD


@pytest.fixture
def inputs():
    paths = [os.getenv('PYDYN_PAIRS_' + key) for key in ('MODEL', 'LIBRARY', 'STRUCTURE')]
    if not all(paths):
        pytest.skip('set PYDYN_PAIRS_MODEL/LIBRARY/STRUCTURE for user-model validation')
    model, library, structure = paths
    import gc
    # Each case retains many independent full-size trajectories. Device memory
    # does not trigger Python GC, so collect previous trajectory cycles before
    # starting another ensemble/backend case, and release unused allocator pools.
    def release():
        cp.cuda.runtime.deviceSynchronize()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
    release()
    yield model, library, read(structure, index=0)
    release()


def test_user_nep_packets_match_native(inputs):
    model, library, atoms = inputs
    direct = NEPForceModel(model, library=library, neighbor_backend='pydyn')
    native = NEPForceModel(model, library=library, neighbor_backend='gpumd')
    state = State().from_atoms(atoms)
    for stage in range(3):
        if stage == 1:
            deformation = cp.asarray([[1., .002, 0.], [0., .999, .001], [0., 0., 1.001]])
            state.r = state.r @ deformation; state.box = state.box @ deformation
        elif stage == 2:
            state.r[0] += 2 * state.box[0]
        direct.compute(state); native.compute(state)
        assert abs(float(direct.results['potential_energy'] - native.results['potential_energy'])) / state.N < 2e-5
        cp.testing.assert_allclose(direct.results['forces'], native.results['forces'], rtol=0, atol=3e-4)
        cp.testing.assert_allclose(direct.results['virial'] / state.N, native.results['virial'] / state.N, rtol=0, atol=3e-5)


@pytest.mark.parametrize('ensemble', ['nve', 'nvt', 'npt'])
@pytest.mark.parametrize('backend', ['auto', 'device'])
def test_user_nep_pairs_trajectory_and_deposited_restart(inputs, ensemble, tmp_path, backend):
    model, library, atoms = inputs
    config = SamplingConfig('metad', tuple(map(int, atoms.numbers)), 1, 3., 128,
                            history_capacity=16, deposit_interval=2)
    def make(strict=False):
        state = State().from_atoms(atoms)
        state.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (len(atoms), 3)))
        physical = NEPForceModel(model, library=library, neighbor_backend='pydyn')
        bias = PyGASForceModel(PairMetaD(), config, CudaNeighborList(len(atoms), 128, 3.))
        bias.debug_neighbor_checks = strict
        SharedNeighborList.bind({'nep': physical, 'sampling': bias})
        evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
        integrator = (VelocityVerlet(evaluator) if ensemble == 'nve' else
                      NVTNoseHoover(.1, evaluator) if ensemble == 'nvt' else
                      MTTKNPT(.1, BarostatConfig.iso(1.), evaluator))
        context = SimulationContext(target_temp=300., constraints=[],
            target_stress=TargetStress.constant({'x': 0., 'y': 0., 'z': 0.}) if ensemble == 'npt' else None)
        return Simulation(state, context, .0001, [], integrator, hooks=[bias]), bias, physical

    def compare(a, b):
        sim, bias, _ = a; other, other_bias, _ = b
        for name in ('r', 'p', 'box'):
            cp.testing.assert_allclose(getattr(sim.state, name), getattr(other.state, name), rtol=0, atol=1e-10)
        for descriptor, ext in sim.state.iter_extensions():
            other_ext = other.state.get_extension(descriptor)
            for key, value in vars(ext).items():
                if isinstance(value, cp.ndarray):
                    cp.testing.assert_allclose(value, getattr(other_ext, key), rtol=0, atol=1e-10)
        for mapping in ('current', 'state'):
            for key, value in getattr(bias.runtime, mapping).items():
                torch.testing.assert_close(value, getattr(other_bias.runtime, mapping)[key], rtol=0, atol=1e-10)

    fast, old, strict, separate = make(), make(), make(True), make()
    fast[0].run(4)
    with pair_path('filtered'):
        old[0].run(4)
    strict[0].run(4)
    with geometry_path('separate'):
        separate[0].run(4)
    compare(fast, old); compare(fast, strict); compare(fast, separate)
    prepared = make()
    report = prepared[0].prepare(backend=backend)
    from pydyn.dynamics._native_execution import load_native
    if ensemble == 'npt' and load_native() is not None:
        assert any('Native CUDA' in item for item in report['optimized'])
    prepared[0].run(4)
    if ensemble == 'npt' and hasattr(load_native(), 'ChainExecutor'):
        executors = prepared[0]._execution_plan.chain_executors
        assert len(executors) == 4
        assert all(executor.call_count == 4 for executor in executors)
    compare(fast, prepared)
    from tools._native_execution_reference import native_path
    cupy_prepared = make()
    with native_path(False):
        cupy_prepared[0].prepare()
    cupy_prepared[0].run(4)
    compare(fast, cupy_prepared)
    from tools._prepared_runtime_reference import runtime_path
    interpreted = make()
    with runtime_path('reference'):
        interpreted[0].prepare()
    interpreted[0].run(4)
    compare(fast, interpreted)
    planned = make()
    from pydyn.dynamics import _npt_fusion
    with patch.object(_npt_fusion, 'compile_fragment', new=lambda sim: None):
        planned[0].prepare()
    planned[0].run(4)
    compare(fast, planned)

    if ensemble == 'npt':
        from pydyn.dynamics.ensembles import _linear_kernels
        spectral = make()
        with patch.object(_linear_kernels, 'compatible', return_value=False):
            spectral[0].run(4)
        compare(fast, spectral)
        matrix = make()
        with coefficient_path('matrix'):
            matrix[0].run(4)
        compare(fast, matrix)
    if ensemble == 'npt':
        components = make()
        with drive_path('components'):
            components[0].run(4)
        compare(fast, components)
    if ensemble == 'npt':
        work_reference = make()
        with gradient_path('separate'):
            work_reference[0].run(4)
        compare(fast, work_reference)
    mask_pairs = make()
    with compaction_path('mask'):
        mask_pairs[0].run(4)
    compare(fast, mask_pairs)
    global_bins = make()
    with bin_order_path('global'):
        global_bins[0].run(4)
    compare(fast, global_bins)
    individual = make()
    with handoff_path('individual'):
        individual[0].run(4)
    compare(fast, individual)
    two_pass = make()
    with search_path("two-pass"):
        two_pass[0].run(4)
    compare(fast, two_pass)
    separate_bins = make()
    with preparation_path('separate'):
        separate_bins[0].run(4)
    compare(fast, separate_bins)
    kinetic = make()
    with kinetic_path('separate'):
        kinetic[0].run(4)
    compare(fast, kinetic)
    mask = make()
    with reduction_path('mask'):
        mask[0].run(4)
    compare(fast, mask)
    global_sorted = make()
    with candidate_sort_path('global'):
        global_sorted[0].run(4)
    compare(fast, global_sorted)
    serial_outputs = make()
    with output_path('serial'):
        serial_outputs[0].run(4)
    compare(fast, serial_outputs)
    assert fast[2].evaluation_count == 5
    assert fast[1].runtime.state['saved_cv_nums'].item() == 2
    path = save_checkpoint(fast[0], fast[1], tmp_path / 'pairs.json', physical_id='user-nep-pairs-regression')
    fast[0].run(2)
    resumed = make()
    load_checkpoint(resumed[0], resumed[1], path, physical_id='user-nep-pairs-regression')
    with geometry_path('separate'):
        resumed[0].run(2)
    compare(fast, resumed)
    if ensemble == 'npt':
        with drive_path('components'):
            components[0].run(2)
        compare(fast, components)
    if ensemble == 'npt':
        with gradient_path('separate'):
            work_reference[0].run(2)
        compare(fast, work_reference)
        work_resumed = make()
        load_checkpoint(work_resumed[0], work_resumed[1], path, physical_id='user-nep-pairs-regression')
        with gradient_path('separate'):
            work_resumed[0].run(2)
        compare(fast, work_resumed)
    with compaction_path('mask'):
        mask_pairs[0].run(2)
    compare(fast, mask_pairs)
    prepared[0].run(2)
    cupy_prepared[0].run(2)
    compare(fast, cupy_prepared)
    interpreted[0].run(2)
    compare(fast, interpreted)
    planned[0].run(2)
    compare(fast, prepared); compare(fast, planned)
    prepared_resumed = make()
    load_checkpoint(prepared_resumed[0], prepared_resumed[1], path, physical_id='user-nep-pairs-regression')
    assert prepared_resumed[0]._execution_plan is None
    prepared_resumed[0].prepare(backend=backend); prepared_resumed[0].run(2)
    compare(fast, prepared_resumed)
    prepared_path = tmp_path / 'prepared-checkpoint'
    save_checkpoint(prepared[0], prepared[1], prepared_path, physical_id='user-nep-pairs-regression')
    generic_resumed = make()
    load_checkpoint(generic_resumed[0], generic_resumed[1], prepared_path, physical_id='user-nep-pairs-regression')
    generic_resumed[0].run(1); prepared[0].run(1)
    compare(prepared, generic_resumed)
    pairs_resumed = make()
    load_checkpoint(pairs_resumed[0], pairs_resumed[1], path, physical_id='user-nep-pairs-regression')
    with compaction_path('mask'):
        pairs_resumed[0].run(2)
    compare(fast, pairs_resumed)
    with bin_order_path('global'):
        global_bins[0].run(2)
    compare(fast, global_bins)
    bin_resumed = make()
    load_checkpoint(bin_resumed[0], bin_resumed[1], path, physical_id='user-nep-pairs-regression')
    with bin_order_path('global'):
        bin_resumed[0].run(2)
    compare(fast, bin_resumed)
    with handoff_path('individual'):
        individual[0].run(2)
    compare(fast, individual)
    with search_path('two-pass'):
        two_pass[0].run(2)
    compare(fast, two_pass)
    with preparation_path('separate'):
        separate_bins[0].run(2)
    compare(fast, separate_bins)
    with kinetic_path('separate'):
        kinetic[0].run(2)
    compare(fast, kinetic)
    with reduction_path('mask'):
        mask[0].run(2)
    compare(fast, mask)
    with output_path('serial'):
        serial_outputs[0].run(2)
    compare(fast, serial_outputs)
    with candidate_sort_path('global'):
        global_sorted[0].run(2)
    compare(fast, global_sorted)
    if ensemble == 'npt':
        with patch.object(_linear_kernels, 'compatible', return_value=False):
            spectral[0].run(2)
        compare(fast, spectral)
        with coefficient_path('matrix'):
            matrix[0].run(2)
        compare(fast, matrix)
