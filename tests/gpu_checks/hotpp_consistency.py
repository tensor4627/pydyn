"""Opt-in real HotPP consistency checks; run outside pytest's mocked Torch.

Uses identical weights with the ordinary MiaoForceModel input/output path,
compiled CUDA Graph inference, and an eager FP64 + ASE-neighbor oracle.
No throughput benchmark. Small trajectories pause between chunks by default.
"""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import time

import cupy as cp
import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list

from pydyn import State, SimulationContext, TargetStress, ForceEvaluator, VerletCudaNeighborList
from pydyn.constants import Constants
from pydyn.dynamics import Simulation, VelocityVerlet, OptimizedVelocityVerlet, NVTNoseHoover, MTTKNPT
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces.hotpp_force import MiaoForceModel, OptimizedMiaoForceModel
from pydyn.forces.ml import cupy_to_torch
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL

PROPS = (POTENTIAL_ENERGY, FORCES, VIRIAL)


class EagerOrdinary(MiaoForceModel):
    """Use the ordinary adapter with the exact same eager checkpoint weights."""
    def __init__(self, neighbor, model):
        self._source = model
        super().__init__(neighbor, model_file="<same eager weights>")

    def load_torchscript_model(self, _):
        return copy.deepcopy(self._source).cuda().eval().requires_grad_(False)


def oracle(model, state):
    i, j, shifts = neighbor_list('ijS', state.to_atoms(), float(model.cutoff))
    data = {
        'atomic_number': cupy_to_torch(state.atomic_number, dtype=torch.int64),
        'coordinate': cupy_to_torch(state.r, dtype=torch.float64),
        'idx_i': torch.as_tensor(i, dtype=torch.int64, device='cuda'),
        'idx_j': torch.as_tensor(j, dtype=torch.int64, device='cuda'),
        'offset': torch.as_tensor(shifts @ cp.asnumpy(state.box), dtype=torch.float64, device='cuda'),
        'n_atoms': torch.tensor([state.N], device='cuda'),
        'n_edges': torch.tensor([len(i)], device='cuda'),
        'batch': torch.zeros(state.N, dtype=torch.int64, device='cuda'),
        'scaling': torch.eye(3, dtype=torch.float64, device='cuda').view(1,3,3),
        'cell': cupy_to_torch(state.box).view(1,3,3),
        'volume': state.volume.item()*torch.ones(1, dtype=torch.float64, device='cuda'),
        'n_batch': torch.tensor(1, device='cuda'), 'n_dim': torch.tensor(3, device='cuda'),
    }
    out = model(data, properties=['energy','forces','virial'], create_graph=False)
    values = {POTENTIAL_ENERGY: out['energy_p'][0].detach().cpu().numpy(),
              FORCES: out['forces_p'].detach().cpu().numpy(),
              VIRIAL: out['virial_p'][0].detach().cpu().numpy()}
    return values, set(zip(i.tolist(), j.tolist(), map(tuple, shifts.tolist())))


def cpu_results(model, state, context=None):
    model.compute(state, context, properties=list(PROPS))
    return {k: cp.asnumpy(v).copy() for k,v in model.results.items()}


def errors(actual, expected, n):
    return {'energy_eV_atom': float(abs(actual[POTENTIAL_ENERGY]-expected[POTENTIAL_ENERGY]))/n,
            'force_eV_A': float(np.max(abs(actual[FORCES]-expected[FORCES]))),
            'virial_eV_atom': float(np.max(abs(actual[VIRIAL]-expected[VIRIAL])))/n}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--structure', type=Path, required=True)
    p.add_argument('--torchscript', type=Path, help='optional non-frozen TorchScript export of the identical weights')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--dt-fs', type=float, default=0.25)
    p.add_argument('--pause', type=float, default=2)
    args = p.parse_args()
    if args.steps < 1 or args.dt_fs <= 0 or args.pause < 0:
        p.error('steps/dt must be positive and pause nonnegative')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    model = torch.load(args.model, map_location='cuda', weights_only=False).eval().requires_grad_(False)
    truth = copy.deepcopy(model).double()
    atoms = read(args.structure)
    if len(atoms)>256:
        p.error('Use <=256 atoms for this bounded validation')
    initial = State().from_atoms(atoms)
    rng = np.random.default_rng(20260918)
    velocities = rng.normal(size=(initial.N,3))*np.sqrt(Constants.kB*300/(atoms.get_masses()[:,None]*Constants.mv2_to_e))
    velocities -= (velocities*atoms.get_masses()[:,None]).sum(axis=0)/atoms.get_masses().sum()
    initial.p = cp.asarray(velocities*atoms.get_masses()[:,None])
    def neighbor():
        return VerletCudaNeighborList(initial.N, 64, float(model.cutoff), skin=0.5)
    fast = OptimizedMiaoForceModel(neighbor(), copy.deepcopy(model), runtime_properties=PROPS)
    ordinary = (MiaoForceModel(neighbor(), model_file=str(args.torchscript))
                if args.torchscript else EagerOrdinary(neighbor(), model))
    if args.torchscript:
        expected, actual = model.state_dict(), ordinary.model.state_dict()
        assert expected.keys()==actual.keys(), 'TorchScript state keys differ'
        assert all(torch.equal(value,actual[key]) for key,value in expected.items()), 'TorchScript weights differ'
    limits = {'energy_eV_atom': 1e-4, 'force_eV_A': 1e-3, 'virial_eV_atom': 1e-3}
    report = {'atoms': initial.N, 'steps': args.steps, 'dt_fs': args.dt_fs,
              'limits': limits, 'static': [], 'trajectories': [], 'passed': False}
    def save():
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    def check_values(actual, expected, n):
        result = errors(actual, expected, n)
        assert all(np.isfinite(v) and v <= limits[k] for k,v in result.items()), result
        return result
    # Exact ordinary reads may reuse outputs; in-place mutations must invalidate.
    cached_state = initial.copy()
    cpu_results(fast,cached_state)
    count = fast.evaluation_count
    cpu_results(fast,cached_state)
    assert fast.evaluation_count==count
    cached_state.r[0,0] += 0.002
    cpu_results(fast,cached_state)
    assert fast.evaluation_count==count+1
    fast.compute_fresh(cached_state,None,list(PROPS))
    assert not fast.cache_matches(cached_state,None)
    fast.publish_fresh_cache = True
    fast.compute_fresh(cached_state,None,list(PROPS))
    count = fast.evaluation_count
    cpu_results(fast,cached_state)
    assert fast.evaluation_count==count
    fast.publish_fresh_cache = False
    report['cache_reuse_mutation_and_publish_checked'] = True
    for case in ('initial','reuse','skew','rebuild','wrapped','mixed_pbc'):
        state = initial.copy()
        if case == 'reuse': state.r += cp.asarray(rng.normal(0,0.005,state.r.shape))
        if case == 'skew':
            transform = cp.asarray([[1.002,0.006,0.002],[0,0.998,0.003],[0,0,1.]])
            state.r = state.r @ transform; state.box = state.box @ transform
        if case == 'rebuild': state.r[:,0] += 0.6
        if case == 'wrapped': state.r = (state.r @ cp.linalg.inv(state.box) % 1) @ state.box
        if case == 'mixed_pbc': state.pbc = np.array([True,True,False])
        actual = cpu_results(fast, state)
        normal = cpu_results(ordinary, state)
        ref, edges = oracle(truth, state)
        i,j,_ = fast.neighbor_list.find_neighbor(state)
        got = set(zip(cp.asnumpy(i).tolist(),cp.asnumpy(j).tolist(),map(tuple,cp.asnumpy(fast.neighbor_list.last_image_shifts).tolist())))
        assert got == edges and len(got)==len(i), case
        row = {'case': case, 'vs_ordinary': check_values(actual,normal,state.N),
               'vs_fp64_ase': check_values(actual,ref,state.N), 'edges_equal': True}
        report['static'].append(row); save(); print(row, flush=True)
        cp.cuda.Stream.null.synchronize(); time.sleep(args.pause)
    for kind in ('nve','nvt','npt'):
        fast.invalidate_results(); ordinary.invalidate_results()
        def make_sim(provider, state, optimized):
            context = SimulationContext(target_temp=300., constraints=[],
                target_stress=TargetStress.constant({'x':0.,'y':0.,'z':0.},unit='GPa'))
            evaluator = ForceEvaluator.from_model(provider)
            if kind=='nve':
                ensemble = (OptimizedVelocityVerlet if optimized else VelocityVerlet)(evaluator)
            elif kind=='nvt':
                ensemble = NVTNoseHoover(t_tau=0.1,force_evaluator=evaluator)
            else:
                ensemble = MTTKNPT(t_tau=0.1,barostat=BarostatConfig(('x','y','z'),'xyz',p_tau=1.),force_evaluator=evaluator)
            sim = Simulation(state,context,args.dt_fs*0.001,[],ensemble)
            sim.initialize()
            return sim
        sim_fast = make_sim(fast, initial.copy(), True)
        sim_ref = make_sim(ordinary, initial.copy(), False)
        rows = []
        for step in range(args.steps+1):
            if step:
                sim_fast.run(1); sim_ref.run(1)
            a,b = sim_fast.state,sim_ref.state
            row = {'step':step, 'r_A':float(cp.max(cp.abs(a.r-b.r))),
                   'velocity_A_ps':float(cp.max(cp.abs((a.p-b.p)/a.m[:,None]))),
                   'box_A':float(cp.max(cp.abs(a.box-b.box)))}
            row.update(check_values(cpu_results(fast,a,sim_fast.conditions),cpu_results(ordinary,b,sim_ref.conditions),a.N))
            assert row['r_A']<1e-5 and row['velocity_A_ps']<0.005 and row['box_A']<1e-5, row
            row['temperature_K'] = abs(float(sim_fast.conditions.get_temperature(a))-float(sim_ref.conditions.get_temperature(b)))
            assert row['temperature_K']<0.01, row
            for extension in ('nh_thermostat','mttk_barostat'):
                if a.has_extension(extension):
                    for field in ('eta','p_eta','Q','box_p','W'):
                        av,bv = getattr(a.get_extension(extension),field,None),getattr(b.get_extension(extension),field,None)
                        if av is not None:
                            assert bool(cp.allclose(cp.asarray(av),cp.asarray(bv),rtol=1e-4,atol=1e-5)), (kind,extension,field)
            rows.append(row)
            if step%5==0:
                cp.cuda.Stream.null.synchronize(); time.sleep(args.pause)
        ref, _ = oracle(truth, sim_fast.state)
        end_oracle = check_values(cpu_results(fast,sim_fast.state,sim_fast.conditions),ref,initial.N)
        entry = {'ensemble':kind, 'frames':rows, 'end_vs_fp64_ase':end_oracle,
                 'box_change_A':float(cp.max(cp.abs(sim_fast.state.box-initial.box))),
                 'max':{k:max(r[k] for r in rows) for k in rows[0] if k!='step'}}
        report['trajectories'].append(entry); save(); print({k:v for k,v in entry.items() if k!='frames'},flush=True)
        if kind=='npt':
            assert entry['box_change_A']>1e-8, 'NPT test did not exercise a changing cell'
    report['captures'] = fast.runtime.captures
    report['neighbor_rebuilds'] = fast.neighbor_list.rebuild_count
    report['neighbor_reuses'] = fast.neighbor_list.reuse_count
    paths = [args.model,args.structure,Path(__file__)]
    if args.torchscript: paths.append(args.torchscript)
    for module in ('pydyn.forces.hotpp_force','pydyn.dynamics.driver','pydyn.dynamics.ensembles.optimized_verlet','hotpp.inference'):
        paths.append(Path(importlib.import_module(module).__file__))
    report['sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    report['passed'] = True; save()
    print('PASS: ordinary/compiled/FP64-ASE static checks and NVE/NVT/NPT short trajectories',flush=True)


if __name__=='__main__':
    main()
