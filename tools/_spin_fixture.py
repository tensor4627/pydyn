"""Deterministic small Heisenberg/Landau fixtures for native-path validation.

Spin NVT/NPT include ASE EMT atomic forces; timings describe this fixture only.
"""
import cupy as cp
import numpy as np
from ase.build import bulk
from pydyn import State, SimulationContext, TargetStress
from pydyn.state import SpinExtension, CanonicalSpinExtension
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import TSPINNVE, TSPINNVT, SpinLLG, SpinNVTNoseHoover, SpinMTTKNPT, BarostatConfig
from pydyn.forces import ForceEvaluator
from pydyn.forces.evaluator import ForceRegistry
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.heisenberg_force import HeisenbergForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import SPIN_TORQUES, MAGNETIC_ENERGY
from pydyn.neighbors.cuda_neighbor import CudaNeighborList


def make(kind, empty=False, pair=False):
    if pair:
        from ase import Atoms
        atoms = Atoms('Cu2', positions=[[0.,0.,0.],[1.,0.,0.]], cell=np.eye(3)*10., pbc=True)
    else:
        atoms = bulk('Cu',cubic=True)*(2,2,2)
    state = State().from_atoms(atoms)
    rng = np.random.default_rng(913)
    state.p = cp.asarray(rng.normal(0,1.,(state.N,3)))
    moments = cp.asarray(rng.normal(0,1.,(state.N,3)))
    if kind.startswith('tspin'):
        mask = cp.arange(state.N)%3!=0
        if empty: mask[:] = False
        momenta = cp.asarray(rng.normal(0,.2,(state.N,3)))
        moments[~mask]=0.;momenta[~mask]=0.
        state.register_extension(CanonicalSpinExtension(moments,momenta,cp.ones(state.N),mask))
        evaluator = ForceEvaluator.from_model(LandauHeisenbergForceModel(a=.7,b=.1,J=.01,cutoff=3.,neighbor_list=CudaNeighborList(state.N,64,3.)))
        ensemble = TSPINNVE(evaluator) if kind=='tspin_nve' else TSPINNVT(.1,evaluator)
    else:
        state.register_extension(SpinExtension(moments))
        magnetic = HeisenbergForceModel(J=.01,cutoff=3.,neighbor_list=CudaNeighborList(state.N,64,3.))
        registry = ForceRegistry.from_model(EMTForceModel())
        registry.register([SPIN_TORQUES,MAGNETIC_ENERGY],magnetic)
        evaluator = ForceEvaluator(registry)
        ensemble = (SpinLLG(evaluator) if kind=='llg' else SpinNVTNoseHoover(.1,evaluator)
                    if kind=='spin_nvt' else SpinMTTKNPT(.1,BarostatConfig.iso(1.),evaluator))
    context = SimulationContext(target_temp=300.,constraints=[],target_stress=TargetStress(dict.fromkeys(('x','y','z'),0.),unit='GPa'))
    return Simulation(state,context,1e-5,[],ensemble)

