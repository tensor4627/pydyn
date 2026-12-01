"""Runnable real-CUDA MD engineering fixture (units: eV, Angstrom, ps, amu)."""
import cupy as cp
from ase.io import read

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.dynamics.ensembles.nvt import NVTNoseHoover, NVTBerendsen
from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.dynamics import Simulation
from pydyn.state import State

from pydyn.sampling.integrations.pydyn import PyGASForceModel, BiasedForceEvaluator
from .models import STRUCTURE


class HarmonicPair(ForceModel):
    """U = k/2 * (MIC distance - r0)^2, k=1 eV/A^2, r0=1.1 A."""
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]

    def compute(self, state, context, properties=None):
        properties, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        delta = state.r[1] - state.r[0]
        frac = delta @ cp.linalg.inv(state.box)
        delta = (frac - cp.rint(frac)) @ state.box
        distance = cp.linalg.norm(delta)
        gradient = (distance - 1.1) * delta / distance
        self.results = {POTENTIAL_ENERGY: 0.5 * (distance - 1.1)**2,
                        FORCES: cp.stack((gradient, -gradient)),
                        VIRIAL: -cp.outer(delta, gradient)}


PHYSICAL_ID = "engineering-harmonic-pair:k=1eV/A2:r0=1.1A:MIC:v1"
ENSEMBLES = ("nve", "nvt", "berendsen", "npt")


def make_sim(artifact, config, ensemble="nve", log_dir=None, observers=None, *, backend=None):
    state = State()
    state.from_atoms(read(STRUCTURE))
    # Direct PyDyn momentum units, not ASE's implicit time units.
    state.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]], dtype=cp.float64)
    physical = HarmonicPair()
    bias = PyGASForceModel(artifact, config, CudaNeighborList(2, 8, 3.0),
                          log_dir=log_dir, backend=backend)
    evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
    if ensemble == "nve":
        integrator = VelocityVerlet(evaluator)
    elif ensemble == "nvt":
        integrator = NVTNoseHoover(0.1, evaluator)
    elif ensemble == "berendsen":
        integrator = NVTBerendsen(0.1, evaluator)
    elif ensemble == "npt":
        integrator = MTTKNPT(0.1, BarostatConfig.iso(1.0), evaluator)
    else:
        raise ValueError(ensemble)
    context = SimulationContext(target_temp=300.0,
        target_stress=TargetStress.constant({"x": 0.0, "y": 0.0, "z": 0.0}) if ensemble == "npt" else None,
        constraints=[RemoveCOMMomentum()])
    sim = Simulation(state, context, 0.0001, [], integrator,
                     observers=observers, hooks=[bias])
    return sim, bias, physical
