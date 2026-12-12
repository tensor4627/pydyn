"""Run one leg of a classical-NVE or FIRE checkpoint test in its own process."""

import argparse
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np
from ase.build import bulk

from pydyn.context import SimulationContext
from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, VelocityVerlet
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.minimize import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization
from pydyn.state import State


SEED = 838
FMAX = 0.001
# Pick the step from a NumPy parameter sweep, as an optimization script would.
FIRE_DT = np.linspace(0.005, 0.025, 5)[1]


def make_driver(kind, history, *, changed_model=False, changed_dof=False):
    atoms = bulk("Cu", "fcc", a=3.70, cubic=True)
    atoms.positions[0, 0] += 0.08
    state = State().from_atoms(atoms)
    model = EMTForceModel()
    if changed_model:
        model.calculator.set(asap_cutoff=True)
    evaluator = ForceEvaluator.from_model(model)
    context = SimulationContext(target_temp=300)

    def observe(driver):
        history.append(snapshot(kind, driver))

    if kind == "nve":
        driver = Simulation(
            state=state,
            context=context,
            dt=0.0005,
            initializer=[MaxwellBoltzmannDistribution(300.0)],
            ensemble=VelocityVerlet(force_evaluator=evaluator),
        )
        driver.attach(observe)
        return driver

    adapter = AtomDOF(state)
    if changed_dof:
        adapter = CompositeDOF(state, [adapter, CellDOF(state)])
    return Minimization(
        adapter, FIRE(dt_start=FIRE_DT), evaluator, context, observers=[observe]
    )


def snapshot(kind, driver):
    state = driver.state
    result = {
        name: cp.asnumpy(getattr(state, name)).copy()
        for name in ("r", "p", "m", "box", "atomic_number", "pbc")
    }
    result["step"] = np.asarray(driver.step_count)
    if kind == "nve":
        result["time"] = np.asarray(driver.time)
    else:
        result["fire_dt"] = np.asarray(driver.optimizer.dt)
        result["alpha"] = np.asarray(driver.optimizer.alpha)
        if driver.current_forces is not None:
            result["forces"] = cp.asnumpy(driver.current_forces)
    return result


def assert_same(actual, expected):
    assert actual.keys() == expected.keys()
    for field, value in actual.items():
        reference = expected[field]
        assert value.dtype == reference.dtype, field
        assert value.shape == reference.shape, field
        assert value.tobytes() == reference.tobytes(), field


def run(kind, driver, steps):
    if kind == "nve":
        driver.run(steps)
    else:
        driver.run(max_steps=steps, fmax=FMAX)
        assert not driver.converged


def check_rejected_configuration(kind, checkpoint):
    history = []
    if kind == "nve":
        driver = make_driver(kind, history, changed_model=True)
        expected_field = ".asap_cutoff:"
    else:
        driver = make_driver(kind, history, changed_dof=True)
        expected_field = "configuration.dof:"
    state = driver.state
    before = snapshot(kind, driver)
    with patch.object(cp.random, "standard_normal", wraps=cp.random.standard_normal) as draw:
        try:
            driver.restore_checkpoint(checkpoint)
        except ValueError as exc:
            assert expected_field in str(exc), str(exc)
        else:
            raise AssertionError("Restore accepted a different driver configuration")
        draw.assert_not_called()

    assert driver.state is state
    assert_same(snapshot(kind, driver), before)
    assert history == []
    run(kind, driver, 1)
    assert driver.step_count == 1
    assert len(history) == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("nve", "fire"))
    parser.add_argument("leg", choices=("continuous", "prefix", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    checkpoint = args.directory / "step8.npz"
    history = []
    driver = make_driver(args.kind, history)
    resuming = args.leg == "resume"
    if resuming:
        driver.context.target_temp = 300.0
    steps = {"continuous": 20, "prefix": 8, "resume": 12}[args.leg]
    cp.random.seed(SEED + int(resuming))
    with patch.object(cp.random, "standard_normal", wraps=cp.random.standard_normal) as draw:
        if resuming:
            driver.restore_checkpoint(checkpoint)
            assert driver.step_count == 8
            assert history == []
            if args.kind == "fire":
                assert driver.optimizer.dt != FIRE_DT
                assert not driver.converged
            boundary = snapshot(args.kind, driver)
        run(args.kind, driver, steps)
        assert draw.call_count == int(args.kind == "nve" and not resuming)

    first_step = 9 if resuming else 1
    assert [int(frame["step"]) for frame in history] == list(
        range(first_step, first_step + steps)
    )
    if args.leg == "prefix":
        if args.kind == "fire":
            assert driver.optimizer.dt != FIRE_DT
        driver.save_checkpoint(checkpoint)
        assert checkpoint.is_file()

    data = {field: np.stack([frame[field] for frame in history]) for field in history[0]}
    if resuming:
        data.update({f"restored_{field}": value for field, value in boundary.items()})
        check_rejected_configuration(args.kind, checkpoint)
    np.savez(args.directory / f"{args.leg}.npz", **data)


if __name__ == "__main__":
    main()
