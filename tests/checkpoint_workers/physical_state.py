"""Continue a force model whose restraint is anchored at its first evaluation."""
import sys
from pathlib import Path

import cupy as cp
import numpy as np
from ase import Atoms

from pydyn import FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, ForceEvaluator, SimulationContext, State
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel, LinearCombinationForceModel
from pydyn.forces.base import ForceModel
from pydyn.mc import CanonicalTarget, CartesianSpinMove, ForceEvaluatorEnergy, MetropolisSampler, MonteCarlo
from pydyn.minimize import AtomDOF, FIRE, Minimization
from pydyn.state import CanonicalSpinExtension


class InitialFrameRestraint(ForceModel):
    """Use the initial positions or spins as harmonic restraint centers."""

    def __init__(self, *, spin=False):
        super().__init__()
        self.spin = spin
        self.implemented_properties = (MAGNETIC_ENERGY,) if spin else (FORCES, POTENTIAL_ENERGY)
        self.reference = None
        self.exports = self.imports = 0

    def checkpoint_identity(self):
        return {"spin": self.spin, "stiffness": 2.0}

    def state_dict(self, state, conditions):
        self.exports += 1
        return {"reference": cp.asnumpy(self.reference)}

    def load_state_dict(self, payload, state, conditions):
        self.imports += 1
        self.reference = cp.asarray(payload["reference"])

    def compute(self, state, context, properties=None):
        coordinates = state.spin.spins if self.spin else state.r
        if self.reference is None:
            self.reference = coordinates.copy()
        delta = coordinates - self.reference
        energy = cp.sum(delta**2)
        if self.spin:
            self.results[MAGNETIC_ENERGY] = energy
        else:
            self.results[FORCES] = -2.0 * delta
            self.results[POTENTIAL_ENERGY] = energy


def create(kind):
    state = State().from_atoms(Atoms("Cu2", positions=[[1., 2., 3.], [3.9, 2., 3.]], cell=[10.] * 3))
    restraint = InitialFrameRestraint(spin=(kind == "mc"))
    evaluator = ForceEvaluator.from_model(restraint)
    context = SimulationContext(target_temp=300.0)
    if kind == "mc":
        spins = cp.asarray([[0.2, -0.1, 0.05], [-0.15, 0.08, 0.03]])
        state.register_extension(CanonicalSpinExtension(spins=spins, momenta=cp.zeros_like(spins),
                                                       inertias=cp.ones(2), active_mask=cp.ones(2, bool)))
        sampler = MetropolisSampler([CartesianSpinMove(0.1)], ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
                                    CanonicalTarget(), seed=23)
        return MonteCarlo(state, context, sampler), restraint
    if kind in ("composite", "fire"):
        model = LinearCombinationForceModel({"physical": EMTForceModel(), "restraint": restraint})
        evaluator = ForceEvaluator.from_model(model)
        # Also expose the unscaled restraint energy through the explicit property route.
        evaluator.registry.register(POTENTIAL_ENERGY, restraint)
    if kind == "fire":
        return Minimization(AtomDOF(state), FIRE(), evaluator, context), restraint
    state.p = cp.asarray([[300., 0., 0.], [-150., 0., 0.]])
    return Simulation(state, context, 0.001, [], VelocityVerlet(evaluator)), restraint


def main(kind, leg, directory):
    driver, model = create(kind)
    path = directory / "checkpoint.npz"
    if leg == "resume":
        driver.restore_checkpoint(path)
        assert driver.step_count == 4 and model.imports == 1
    steps = {"control": 5, "prefix": 4, "resume": 1}[leg]
    if kind == "fire":
        driver.run(steps, fmax=1e-8)
    else:
        driver.run(steps)
    if leg == "prefix":
        driver.save_checkpoint(path)
        assert model.exports == 1
    assert driver.step_count == (4 if leg == "prefix" else 5)
    snapshot = {"positions": driver.state.r, "momenta": driver.state.p, "reference": model.reference}
    if kind == "mc":
        snapshot["spins"] = driver.state.spin.spins
    np.savez(directory / f"{leg}.npz", **{key: cp.asnumpy(value) for key, value in snapshot.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
