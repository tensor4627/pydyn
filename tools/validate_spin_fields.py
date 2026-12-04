"""Bounded static E/F_m/B parity and shared-SIB checks (no training).

Run as ``python -m tools.validate_spin_fields --help`` from the project root.
The factory is a caller-owned ``module:callable`` returning a loaded eager model.
Input ASE frames require info['spin'], info['energy'], info['magnetic_forces'];
Fe sites and their nearest Al markers define the reference polar normals.
"""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from ase.neighborlist import neighbor_list

from pydyn import State, SimulationContext
from pydyn.constants import Constants
from pydyn.state import SpinExtension
from pydyn.forces import EagerSOCMiaoForceModel, InterfacialDMIForceModel, ForceEvaluator
from pydyn.forces.properties import MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES
from pydyn.neighbors import SmallCellNeighborList
from pydyn.dynamics.ensembles.spin import SIBSpinOp

DT_PS = .001
ALPHA = .1
TEMPERATURE_K = 0.
SEED = 20261020
# Keep the static label convention explicit and record PyDyn's constant too.
LABEL_MU_B_EV_T = 5.7883817555e-5
LABEL_ATOL = 1e-12
ADAPTER_ATOL = 5e-8
ADAPTER_RTOL = 5e-5


def model_fingerprint(model):
    """Hash complete loaded tensor state without serializing executable objects."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not isinstance(value, torch.Tensor):
            raise TypeError('The validation fingerprint requires tensor state_dict entries')
        value = value.detach().cpu().contiguous()
        digest.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def field_to_tesla(fm, mu_B_eV_T=LABEL_MU_B_EV_T):
    """F_m in eV/mu_B -> Tesla; SPIN_TORQUES is not a Tesla field."""
    return fm / mu_B_eV_T


def packet(provider, state):
    provider.compute(state, SimulationContext())
    return {k: cp.asnumpy(provider.results[k]).copy()
            for k in (MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES)}


def ase_oracle(model, state, cutoff, dtype=torch.float32):
    """Original eager forward on fresh inputs and independent ASE neighbors."""
    from ase import Atoms
    atoms = Atoms(numbers=cp.asnumpy(state.atomic_number), positions=cp.asnumpy(state.r),
                  cell=cp.asnumpy(state.box), pbc=cp.asnumpy(state.pbc))
    i, j, shifts = neighbor_list('ijS', atoms, cutoff, self_interaction=False)
    def tensor(value, kind=dtype):
        return torch.tensor(value, dtype=kind, device='cuda')
    data = {'atomic_number': tensor(atoms.numbers, torch.int64),
            'idx_i': tensor(i, torch.int64), 'idx_j': tensor(j, torch.int64),
            'coordinate': tensor(atoms.positions), 'offset': tensor(shifts @ atoms.cell.array),
            'spin': tensor(cp.asnumpy(state.spin.spins)).requires_grad_(True),
            'n_atoms': tensor([state.N], torch.int64), 'n_edges': tensor([len(i)], torch.int64),
            'batch': tensor(np.zeros(state.N), torch.int64),
            'cell': tensor(atoms.cell.array).reshape(1, 3, 3),
            'scaling': torch.eye(3, device='cuda', dtype=dtype).reshape(1, 3, 3),
            'volume': tensor([float(state.volume)]),
            'n_batch': tensor(1, torch.int64), 'n_dim': tensor(3, torch.int64)}
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast('cuda', enabled=False):
        out = model(data, ['energy', 'magnetic_forces'], create_graph=False)
    return {MAGNETIC_ENERGY: out['energy_p'][0].detach().cpu().numpy().copy(),
            MAGNETIC_FORCES: out['magnetic_forces_p'].detach().cpu().numpy().copy()}


def short_sib(provider, initial, steps=4):
    """Both providers enter the same checked SIB operator with fixed settings."""
    if not 1 <= steps <= 8:
        raise ValueError('This validation entry accepts 1..8 SIB steps')
    state = initial.copy()
    nominal, geometry = state.spin.magnitude.copy(), state.r.copy()
    op = SIBSpinOp(ForceEvaluator.from_model(provider), alpha_t=ALPHA)
    cp.random.seed(SEED)
    for _ in range(steps):
        op.apply(state, SimulationContext(target_temp=TEMPERATURE_K), DT_PS)
        cp.testing.assert_array_equal(state.spin.magnitude, nominal)
        assert bool(cp.isfinite(state.spin.spins).all())
        cp.testing.assert_array_equal(state.spin.spins[nominal == 0], cp.zeros_like(state.spin.spins[nominal == 0]))
    cp.testing.assert_array_equal(state.r, geometry)
    active = nominal > .01
    error = float(cp.max(cp.abs(cp.linalg.norm(state.spin.vector[active], axis=1) - 1))) if bool(active.any()) else 0.
    if error > 1e-12:
        raise AssertionError(f'SIB spin length error {error}')
    return {'steps': steps, 'max_length_error': error, 'finite': True}


def marker_reference(atoms, *, moment=1., magnetic_Z=26, marker_Z=13, bond_cutoff=2.500001):
    """Nonperiodic label protocol: each magnetic atom's nearest marker defines n.

    Half bonds join active sites closer than bond_cutoff; the normalized sum
    of their endpoint normals gives the bond normal. General geometries can
    construct InterfacialDMIForceModel directly with explicit bonds/normals.
    """
    if atoms.pbc.any():
        raise ValueError('The nearest-marker label helper is nonperiodic')
    active, markers = np.flatnonzero(atoms.numbers == magnetic_Z), np.flatnonzero(atoms.numbers == marker_Z)
    if not len(active) or not len(markers) or moment <= .01:
        raise ValueError('Need active magnetic sites, markers and a nominal moment > .01 mu_B')
    r = atoms.positions
    nearest = np.argmin(np.linalg.norm(r[active, None] - r[None, markers], axis=-1), axis=1)
    normals = r[markers[nearest]] - r[active]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    distance = np.linalg.norm(r[active, None] - r[None, active], axis=-1)
    ii, jj = np.where(np.triu((distance > 1e-8) & (distance < bond_cutoff), k=1))
    n = normals[ii] + normals[jj]
    spin = np.asarray(atoms.info['spin'], dtype=float)
    if not np.all(spin[atoms.numbers != magnetic_Z] == 0):
        raise ValueError('All marker moments must be zero')
    if not np.allclose(np.linalg.norm(spin[active], axis=1), moment, rtol=0, atol=1e-12):
        raise ValueError('Static moments disagree with the fixed nominal moment')
    # Nonperiodic source frames may have zero cell. Use a finite containing box
    # without changing coordinates or neighbors.
    state = State(r=cp.asarray(r), p=cp.zeros((len(atoms), 3)), m=cp.asarray(atoms.get_masses()),
                  box=cp.asarray(atoms.cell.array if abs(np.linalg.det(atoms.cell.array)) > 0 else np.eye(3) * (np.ptp(r, axis=0).max() + 8)),
                  atomic_number=cp.asarray(atoms.numbers), pbc=cp.asarray(atoms.pbc),
                  extensions=[SpinExtension(cp.asarray(spin))])
    state.spin.magnitude[:] = 0
    state.spin.magnitude[active] = moment
    state.spin.inv_magnitude[:] = 0
    state.spin.inv_magnitude[active] = 1 / moment
    state.spin.vector[:] = cp.asarray(spin / moment)
    reference = InterfacialDMIForceModel(np.stack((active[ii], active[jj]), axis=1), normals=n,
                                        magnetic_mask=state.spin.magnitude > .01)
    return state, reference


def errors(actual, expected, active):
    de = float(abs(actual[MAGNETIC_ENERGY] - expected[MAGNETIC_ENERGY]))
    df = actual[MAGNETIC_FORCES][active] - expected[MAGNETIC_FORCES][active]
    return {'energy_abs_eV': de, 'force_max_eV_per_muB': float(np.max(abs(df))),
            'force_rms_eV_per_muB': float(np.sqrt(np.mean(df**2))),
            'B_max_T': float(np.max(abs(field_to_tesla(df))))}


def validate_case(atoms, model, *, cutoff=3., moment=1., sib=False):
    state, reference = marker_reference(atoms, moment=moment)
    active = cp.asnumpy(state.spin.magnitude > .01)
    label = {MAGNETIC_ENERGY: np.asarray(atoms.info['energy']),
             MAGNETIC_FORCES: np.asarray(atoms.info['magnetic_forces'])}
    ref = packet(reference, state)
    np.testing.assert_allclose(ref[MAGNETIC_ENERGY], label[MAGNETIC_ENERGY], atol=LABEL_ATOL, rtol=0)
    np.testing.assert_allclose(ref[MAGNETIC_FORCES][active], label[MAGNETIC_FORCES][active], atol=LABEL_ATOL, rtol=0)
    soc = EagerSOCMiaoForceModel(SmallCellNeighborList(cutoff), model, cutoff=cutoff,
                                magnetic_mask=state.spin.magnitude > .01)
    actual = packet(soc, state)
    original = ase_oracle(copy.deepcopy(soc.model), state, cutoff)
    for key in (MAGNETIC_ENERGY, MAGNETIC_FORCES):
        np.testing.assert_allclose(actual[key], original[key], rtol=ADAPTER_RTOL, atol=ADAPTER_ATOL)
    original64 = ase_oracle(copy.deepcopy(soc.model).double(), state, cutoff, torch.float64)
    result = {'reference_vs_full_labels': errors(ref, label, active),
              'adapter_vs_original_fp32': errors(actual, original, active),
              'fp32_vs_same_weights_fp64': errors(actual, original64, active),
              'model_vs_full_labels': errors(actual, label, active)}
    # Validate the raw off-sphere input route independently too.
    state.spin.vector[active] *= .8
    off = packet(soc, state)
    original_off = ase_oracle(copy.deepcopy(soc.model), state, cutoff)
    for key in (MAGNETIC_ENERGY, MAGNETIC_FORCES):
        np.testing.assert_allclose(off[key], original_off[key], rtol=ADAPTER_RTOL, atol=ADAPTER_ATOL)
    result['off_sphere_adapter_vs_original'] = errors(off, original_off, active)
    if sib:
        initial, _ = marker_reference(atoms, moment=moment)
        result['SIB_reference'] = short_sib(reference, initial)
        result['SIB_soc'] = short_sib(soc, initial)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factory', required=True, help='module:callable returning an already loaded eager model')
    parser.add_argument('--frames', required=True, type=Path, help='ASE trajectory containing full static labels')
    parser.add_argument('--indices', default='0,1,2,3', help='at most 8 comma-separated frame indices')
    parser.add_argument('--cutoff', type=float, default=3., help='original HOTPP input cutoff in Angstrom')
    parser.add_argument('--moment', type=float, default=1., help='fixed nominal moment in mu_B')
    parser.add_argument('--output', type=Path, help='optional untracked JSON evidence path')
    args = parser.parse_args()
    indices = [int(i) for i in args.indices.split(',')]
    if not 1 <= len(indices) <= 8 or min(indices) < 0:
        parser.error('Select 1..8 nonnegative static frame indices')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module, factory = args.factory.split(':')
    model = getattr(importlib.import_module(module), factory)()
    fingerprint = model_fingerprint(model)
    from ase.io.trajectory import Trajectory
    with Trajectory(str(args.frames)) as traj:
        cases = [validate_case(traj[i], model, cutoff=args.cutoff, moment=args.moment, sib=k == 0)
                 for k, i in enumerate(indices)]
    import pydyn
    report = {'indices': indices, 'dt_ps': DT_PS, 'alpha': ALPHA, 'temperature_K': TEMPERATURE_K,
              'seed': SEED, 'state_dtype': 'float64', 'model_dtype': 'float32',
              'B_unit': 'Tesla = F_m / label_mu_B_eV_T', 'label_mu_B_eV_T': LABEL_MU_B_EV_T,
              'pydyn_mu_B_eV_T': Constants.mu_B,
              'tolerances': {'label_atol': LABEL_ATOL, 'adapter_atol': ADAPTER_ATOL, 'adapter_rtol': ADAPTER_RTOL},
              'provenance': {'factory': args.factory, 'model_state_sha256': fingerprint,
                             'frames_sha256': hashlib.sha256(args.frames.read_bytes()).hexdigest(),
                             'pydyn': str(Path(pydyn.__file__).resolve()), 'torch': torch.__version__,
                             'cupy': cp.__version__, 'cutoff_A': args.cutoff, 'moment_muB': args.moment},
              'cases': cases}
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')


if __name__ == '__main__':
    main()
