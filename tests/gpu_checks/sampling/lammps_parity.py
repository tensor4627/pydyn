"""Reuse the GaN/NEP GPU-Sampling fixture for actual LAMMPS+PLUMED parity.

The mean directed MIC-distance CV is represented by explicit unordered
DISTANCE actions and their mean. This mapping is valid only while the complete
cutoff graph is unchanged; every evaluated frame is checked. Eight 0.1 fs NVE
steps validate implementation alignment, not sampling convergence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cupy as cp
import numpy as np
from ase.io import read, write

from pygas.pydyn import PyGASForceModel
from pygas.runtime import SamplingConfig
from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel, NEPForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.state import State


def graph(positions, cell):
    left, right = np.triu_indices(len(positions), 1)
    delta = positions[right] - positions[left]
    delta -= np.rint(delta @ np.linalg.inv(cell)) @ cell
    keep = np.linalg.norm(delta, axis=1) < 3.0
    return np.stack((left[keep], right[keep]), axis=1)


def dump_frames(path):
    lines = iter(path.read_text().splitlines())
    frames = []
    for header in lines:
        assert header == 'ITEM: TIMESTEP', header
        step = int(next(lines))
        assert next(lines) == 'ITEM: NUMBER OF ATOMS'
        count = int(next(lines))
        assert next(lines).startswith('ITEM: BOX BOUNDS pp pp pp')
        bounds = np.asarray([list(map(float, next(lines).split())) for _ in range(3)])
        assert bounds.shape == (3, 2), 'This fixture requires an orthogonal periodic box'
        names = next(lines).split()[2:]
        expected = ['id', 'type', 'xu', 'yu', 'zu', 'fx', 'fy', 'fz',
                    'f_physical[1]', 'f_physical[2]', 'f_physical[3]']
        assert names == expected, names
        values = np.asarray([list(map(float, next(lines).split())) for _ in range(count)])
        np.testing.assert_array_equal(values[:, 0], np.arange(1, count + 1))
        frames.append({'step': step, 'cell': np.diag(bounds[:, 1] - bounds[:, 0]),
                       'positions': values[:, 2:5], 'forces': values[:, 5:8],
                       'physical_forces': values[:, 8:11], 'types': values[:, 1]})
    return frames


def thermo_rows(path):
    rows, active = [], False
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts[:4] == ['Step', 'PotEng', 'c_ep', 'f_bias']:
            active = True
            continue
        if active:
            if len(parts) != 16:
                active = False
                continue
            rows.append(list(map(float, parts)))
    return np.asarray(rows)


def virial(pressure, cell, pressure_factor):
    xx, yy, zz, xy, xz, yz = pressure
    return np.asarray([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * (
        np.linalg.det(cell) / pressure_factor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'model', 'library', 'lammps', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--plumed-kernel', type=Path)
    parser.add_argument('--metal-pressure-factor', required=True, type=float,
                        help='force->nktv2p from the matching LAMMPS metal-units source')
    args = parser.parse_args()
    assert np.isfinite(args.metal_pressure_factor) and args.metal_pressure_factor > 0
    for name in ('inputs', 'model', 'library', 'lammps'):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent_report = json.loads((args.inputs / 'report.json').read_text())
    assert parent_report['status'] == 'passed'
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert parent_report['inputs_sha256'][str(args.model)] == digest(args.model)
    initial = read(args.inputs / 'pt/model.xyz')
    if 'mass' in initial.arrays:
        initial.set_masses(initial.arrays['mass'])
    velocities = np.asarray(initial.arrays['vel']) * 1000.0
    edges = graph(initial.positions, initial.cell.array)
    assert len(edges) > 0 and np.all(initial.pbc)
    write(root / 'initial.data', initial, format='lammps-data', atom_style='atomic',
          specorder=['Ga', 'N'], masses=True)
    actions = ['UNITS LENGTH=A ENERGY=eV TIME=ps']
    actions += [f'd{index}: DISTANCE ATOMS={left+1},{right+1}'
                for index, (left, right) in enumerate(edges)]
    arguments = ','.join(f'd{index}' for index in range(len(edges)))
    coefficients = ','.join(format(1.0 / len(edges), '.17g') for _ in edges)
    actions += [f'cv: COMBINE ARG={arguments} COEFFICIENTS={coefficients} PERIODIC=NO',
                'restraint: RESTRAINT ARG=cv AT=2.0 KAPPA=0.2',
                'PRINT ARG=cv,restraint.bias STRIDE=1 FILE=COLVAR FMT=%.17g']
    (root / 'plumed.dat').write_text('\n'.join(actions) + '\n')
    commands = ['units metal', 'atom_style atomic', 'boundary p p p', 'read_data initial.data',
                'pair_style nep', f'pair_coeff * * {args.model} Ga N',
                'neighbor 0.3 bin', 'neigh_modify every 1 delay 0 check yes', 'timestep 0.0001']
    commands += [f'set atom {index+1} vx {x:.17g} vy {y:.17g} vz {z:.17g}'
                 for index, (x, y, z) in enumerate(velocities)]
    # store/force precedes PLUMED at post_force, exposing an independent packet.
    commands += ['fix integration all nve', 'fix physical all store/force',
                 'fix bias all plumed plumedfile plumed.dat outfile plumed.log',
                 'fix_modify bias energy yes virial yes', 'compute ep all pe pair',
                 'compute total all pressure NULL virial', 'compute pair all pressure NULL pair',
                 'thermo 1', 'thermo_style custom step pe c_ep f_bias ' +
                 ' '.join(f'c_{name}[{index}]' for name in ('total', 'pair') for index in range(1, 7)),
                 'thermo_modify format float %.17g',
                 'dump trajectory all custom 1 dump.lammpstrj id type xu yu zu fx fy fz '+
                 'f_physical[1] f_physical[2] f_physical[3]',
                 'dump_modify trajectory sort id format float %.17g', 'run 8']
    (root / 'run.in').write_text('\n'.join(commands) + '\n')
    environment = dict(os.environ, OMP_NUM_THREADS='1')
    if args.plumed_kernel:
        environment['PLUMED_KERNEL'] = str(args.plumed_kernel.resolve(strict=True))
    process = subprocess.run([str(args.lammps), '-in', 'run.in'], cwd=root,
                             env=environment, capture_output=True, text=True)
    (root / 'stdout.log').write_text(process.stdout + process.stderr)
    process.check_returncode()
    frames = dump_frames(root / 'dump.lammpstrj')
    table = thermo_rows(root / 'log.lammps')
    colvar = np.loadtxt(root / 'COLVAR', ndmin=2)
    assert len(frames) == len(table) == len(colvar) == 9
    np.testing.assert_array_equal(table[:, 0], np.arange(9))
    np.testing.assert_allclose(colvar[:, 0], np.arange(9) * 0.0001, rtol=0, atol=1e-15)
    # Some fix_plumed versions request getBias before performCalc. Confirm
    # their exact lag rather than comparing a previous-step scalar to current
    # coordinates. Current PLUMED COLVAR is the independent energy reference.
    raw_bias, current_bias = table[:, 3], colvar[:, 2]
    lagged_bias = np.r_[0., current_bias[:-1]]
    if np.allclose(raw_bias, current_bias, rtol=0, atol=1e-12):
        thermo_bias_timing = 'current'
    elif np.allclose(raw_bias, lagged_bias, rtol=0, atol=1e-12):
        thermo_bias_timing = 'previous step (fix_plumed getBias before performCalc)'
    else:
        raise AssertionError('Unexpected LAMMPS/PLUMED bias scalar timing')
    np.testing.assert_allclose(table[:, 1], table[:, 2] + raw_bias, rtol=0, atol=1e-10)
    cfg = SamplingConfig('static', tuple(map(int, initial.numbers)), 1, 3.0, 64)
    artifact = args.inputs / 'umbrella.pt'
    def make(positions, cell, moving=False):
        geometry = initial.copy()
        geometry.positions, geometry.cell = positions, cell
        state = State().from_atoms(geometry)
        state.p = cp.asarray(velocities * initial.get_masses()[:, None]) if moving else cp.zeros_like(state.p)
        physical = NEPForceModel(args.model, library=args.library)
        bias = PyGASForceModel(artifact, cfg, CudaNeighborList(len(initial), 64, 3.0))
        evaluator = ForceEvaluator.from_model(LinearCombinationForceModel({'physical': physical, 'bias': bias}))
        sim = Simulation(state, SimulationContext(constraints=[]), .0001, [], VelocityVerlet(evaluator), hooks=[bias])
        return sim, bias, physical
    moving, _, _ = make(initial.positions, initial.cell.array, True)
    errors = {key: [] for key in ('position_A', 'cv_A', 'physical_energy_eV', 'bias_energy_eV',
                                 'total_energy_eV', 'physical_force_eV_A', 'bias_force_eV_A',
                                 'total_force_eV_A', 'physical_virial_eV', 'bias_virial_eV', 'total_virial_eV')}
    for index, frame in enumerate(frames):
        np.testing.assert_array_equal(graph(frame['positions'], frame['cell']), edges)
        np.testing.assert_array_equal(frame['types'], np.where(initial.numbers == 31, 1, 2))
        probe, bias, physical = make(frame['positions'], frame['cell'])
        probe.initialize()
        packet = probe.ensemble.force_evaluator.compute(probe.state, probe.conditions)
        energies = {'physical': table[index, 2], 'bias': current_bias[index],
                    'total': table[index, 2] + current_bias[index]}
        forces = {'physical': frame['physical_forces'],
                  'bias': frame['forces'] - frame['physical_forces'], 'total': frame['forces']}
        tensors = {'total': virial(table[index, 4:10], frame['cell'], args.metal_pressure_factor),
                   'physical': virial(table[index, 10:16], frame['cell'], args.metal_pressure_factor)}
        tensors['bias'] = tensors['total'] - tensors['physical']
        for name, values in (('physical', physical.results), ('bias', bias.results), ('total', packet)):
            errors[name + '_energy_eV'].append(abs(float(values['potential_energy']) - energies[name]))
            errors[name + '_force_eV_A'].append(float(np.max(np.abs(cp.asnumpy(values['forces']) - forces[name]))))
            errors[name + '_virial_eV'].append(float(np.max(np.abs(cp.asnumpy(values['virial']) - tensors[name]))))
        errors['cv_A'].append(abs(float(bias.runtime.current['cv_now'][0]) - colvar[index, 1]))
        if index:
            moving.step()
        difference = cp.asnumpy(moving.state.r) - frame['positions']
        difference -= np.rint(difference @ np.linalg.inv(frame['cell'])) @ frame['cell']
        errors['position_A'].append(float(np.max(np.abs(difference))))
    maxima = {name: max(values) for name, values in errors.items()}
    limits = {'position_A': 1e-4, 'cv_A': 1e-10, 'bias_energy_eV': 1e-12,
              'bias_force_eV_A': 1e-11, 'bias_virial_eV': 1e-10}
    for name in ('physical', 'total'):
        limits.update({name + '_energy_eV': 2e-5 * len(initial),
                       name + '_force_eV_A': 3e-4, name + '_virial_eV': 3e-5 * len(initial)})
    result = {'scope': __doc__, 'frames': 9, 'unique_cv_pairs': len(edges),
              'max_abs': maxima, 'limits': limits, 'cutoff_graph_unchanged': True,
              'metal_pressure_factor': args.metal_pressure_factor,
              'energy_reference': 'same-frame pair PE + independent PLUMED COLVAR restraint.bias',
              'raw_thermo_bias_timing': thermo_bias_timing,
              'raw_thermo_bias_same_frame_max_eV': float(np.max(np.abs(raw_bias-current_bias))),
              'sha256': {str(path): digest(path) for path in (args.model, args.library, args.lammps, artifact, root / 'plumed.dat')},
              'status': 'passed' if all(maxima[key] < value for key, value in limits.items()) else 'failed'}
    (root / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    assert result['status'] == 'passed', maxima


if __name__ == '__main__':
    main()
