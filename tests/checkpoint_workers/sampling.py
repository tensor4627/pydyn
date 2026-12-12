"""Run one independent trajectory leg for the MC and sampling restart tests."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from ase import Atoms

from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, TSPINNVT, VelocityVerlet
from pydyn.forces import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, VIRIAL
from pydyn.mc import (
    CanonicalTarget, CartesianSpinMove, ForceEvaluatorEnergy,
    MetropolisSampler, MonteCarlo, MonteCarloUpdater,
)
from pydyn.state import CanonicalSpinExtension, State


def make_mc(kind, proposals, history, *, attempts=None, changed=False):
    atoms = Atoms("Fe3", positions=[[0, 0, 0], [5, 0, 0], [10, 0, 0]], cell=[20] * 3)
    state = State().from_atoms(atoms)
    state.register_extension(
        CanonicalSpinExtension(
            spins=cp.asarray([[0.2, -0.1, 0.05], [0.0, 0.0, 0.0], [-0.15, 0.08, 0.03]]),
            momenta=cp.asarray([[0.04, -0.02, 0.01], [0.0, 0.0, 0.0], [-0.03, 0.01, 0.02]]),
            inertias=cp.asarray([1.0, 2.0, 1.5]),
            active_mask=cp.asarray([True, False, True]),
        )
    )
    model = LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0)
    evaluator = ForceEvaluator.from_model(model)
    move = CartesianSpinMove(0.20 if changed and kind == "mc" else 0.25)
    propose = move.propose

    def observe_proposal(state, conditions, rng):
        proposal = propose(state, conditions, rng)
        proposals.append(proposal)
        return proposal

    move.propose = observe_proposal
    sampler = MetropolisSampler(
        [move], ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]), CanonicalTarget(), seed=23
    )
    context = SimulationContext(target_temp=300.0)

    def observe(driver):
        stats = sampler.statistics[move.name]
        history.append({
            "step": driver.step_count,
            "attempted": stats.attempted,
            "accepted": stats.accepted,
            "rejected": stats.rejected,
            "spins": cp.asnumpy(state.spin.spins),
            "spin_momenta": cp.asnumpy(state.spin.momenta),
        })

    if kind == "mc":
        state.register_extension(state.spin, name="spin_alias")
        return MonteCarlo(state, context, sampler, attempts_per_sweep=attempts,
                          observers=[observe]), sampler
    updater = MonteCarloUpdater(sampler, interval=2 if changed else 3, attempts=2)
    return Simulation(
        state, context, 0.0005, [], TSPINNVT(0.08, evaluator),
        observers=[observe], updaters=[updater],
    ), sampler


def run_mc(kind, leg, directory):
    proposals, history = [], []
    resuming = leg == "resume"
    attempts = 3 if resuming and kind == "mc" else None
    driver, sampler = make_mc(kind, proposals, history, attempts=attempts)
    checkpoint = directory / "checkpoint.npz"
    if resuming:
        driver.restore_checkpoint(checkpoint)
        assert driver.step_count == 7
        assert sampler.attempt_count == (17 if kind == "mc" else 4)
        assert history == proposals == []
        if kind == "mc":
            assert driver.state.spin_alias is driver.state.spin
        rejected, _ = make_mc(kind, [], [], attempts=attempts, changed=True)
        assert_rejected(rejected, checkpoint, ".width:" if kind == "mc" else ".interval:")
    steps = {"continuous": 13, "prefix": 7, "resume": 6}[leg]
    if kind == "mc" and not resuming:
        driver.run(4)
        driver.attempts_per_sweep = 3
        steps -= 4
    driver.run(steps)
    if leg == "prefix":
        driver.save_checkpoint(checkpoint)
    for proposal in proposals:
        assert proposal.status in ("committed", "reverted")
    data = {key: np.stack([frame[key] for frame in history]) for key in history[0]}
    data.update({
        "proposal_site": np.asarray([proposal.patches[0].index for proposal in proposals]),
        "proposal_spin": np.stack([cp.asnumpy(proposal.patches[0].new_value) for proposal in proposals]),
        "decision": np.asarray([proposal.status == "committed" for proposal in proposals]),
    })
    np.savez(directory / f"{leg}.npz", **data)


def hydrogen_state():
    return State().from_atoms(Atoms(
        "H2", positions=[[0.35, 4.0, 4.0], [7.44, 4.0, 4.0]], cell=[8.0] * 3, pbc=True,
    ))


def make_metad(directory, leg, history, *, changed=False, changed_weight=False):
    import torch

    from pygas.pydyn import PyGASForceModel
    from pygas.runtime import SamplingConfig
    from pydyn.forces import LinearCombinationForceModel
    from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
    from tests.gpu_checks.sampling.models import PairMetaD

    state = hydrogen_state()
    artifact = directory / "metad.pt"
    if leg == "continuous":
        torch.jit.save(torch.jit.script(PairMetaD().double().eval()), str(artifact))
    config = SamplingConfig(
        "metad", (1, 1), 1, 2.0, 4, history_capacity=16, deposit_interval=3 if changed else 2,
    )
    bias = PyGASForceModel(
        artifact, config, SmallCellNeighborList(2.0), log_dir=directory / f"{leg}-sampling",
    )
    physical = EMTForceModel()
    profile = LinearCombinationForceModel({"physical": physical, "bias": bias})
    if changed_weight:
        profile.set_weights({"physical": 1.0, "bias": 0.5})
    evaluator = ForceEvaluator.from_model(profile)
    driver = Simulation(
        state, SimulationContext(), 0.0001, [], VelocityVerlet(evaluator), hooks=[bias],
    )

    def observe(sim):
        history.append({
            "step": sim.step_count,
            "r": cp.asnumpy(sim.state.r),
            "p": cp.asnumpy(sim.state.p),
            "deposits": bias.runtime.state["saved_cv_nums"].item(),
            "stored_cv": bias.runtime.state["cv_traj"].cpu().numpy().copy(),
            "cv": bias.runtime.current["cv_now"].cpu().numpy().copy(),
            "bias": bias.runtime.current["bias"].item(),
            "bias_force": cp.asnumpy(bias.results[FORCES]),
        })

    driver.attach(observe)
    return driver, bias


def assert_rejected(driver, checkpoint, field):
    initial_r = driver.state.r.copy()
    try:
        driver.restore_checkpoint(checkpoint)
    except ValueError as exc:
        assert field in str(exc), str(exc)
    else:
        raise AssertionError("Restore accepted an incompatible configuration")
    assert driver.step_count == 0
    assert driver.conditions is None
    cp.testing.assert_array_equal(driver.state.r, initial_r)


def run_bias(kind, leg, directory):
    history = []
    driver, bias = make_metad(directory, leg, history)
    checkpoint = directory / "checkpoint.npz"
    dedicated = leg == "dedicated"
    from pygas.pydyn import load_checkpoint, save_checkpoint

    if leg in ("resume", "dedicated"):
        if dedicated:
            load_checkpoint(driver, directory / "dedicated.state", physical_id="ASE-EMT")
        else:
            driver.restore_checkpoint(checkpoint)
            rejected, _ = make_metad(directory, "bad-config", [], changed=True)
            assert_rejected(rejected, checkpoint, ".deposit_interval:")
            rejected, _ = make_metad(directory, "bad-weight", [], changed_weight=True)
            assert_rejected(rejected, checkpoint, ".components[1][1]:")
        assert driver.step_count == 4
        assert history == []
        assert bias.runtime.last_step == 4
        assert bias.runtime.state["saved_cv_nums"].item() == 2
        assert bias.runtime.model_calls == 0
    steps = {"continuous": 8, "prefix": 4, "resume": 4, "dedicated": 4}[leg]
    driver.run(steps)
    assert bias.runtime.model_calls == steps + int(leg in ("continuous", "prefix"))
    if leg == "prefix":
        driver.save_checkpoint(checkpoint)
        save_checkpoint(driver, directory / "dedicated.state", physical_id="ASE-EMT")
    data = {key: np.stack([frame[key] for frame in history]) for key in history[0]}
    np.savez(directory / f"{leg}.npz", **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("mc", "embedded", "metad"))
    parser.add_argument("leg", choices=("continuous", "prefix", "resume", "dedicated"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.leg == "dedicated" and args.kind != "metad":
        parser.error("the dedicated test leg requires metad")
    runner = run_mc if args.kind in ("mc", "embedded") else run_bias
    runner(args.kind, args.leg, args.directory)


if __name__ == "__main__":
    main()
