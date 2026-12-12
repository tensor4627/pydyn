"""Exercise the standalone pyGAS provider through real PyDyn/CUDA dynamics."""

import cupy as cp
import pytest
import torch
from ase.io import read

from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.state import State

pytest.importorskip("pygas")
from pygas.pydyn import PyGASForceModel, load_checkpoint, save_checkpoint

from .engine import HarmonicPair, PHYSICAL_ID
from .models import PairMetaD, STRUCTURE, fixture_config


def _run_parts(artifact, backend, output):
    config = fixture_config("metad")
    properties = (POTENTIAL_ENERGY, FORCES, VIRIAL)
    observed = []

    def build_sim(log_dir):
        atoms = read(STRUCTURE)
        state = State().from_atoms(atoms)
        state.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]])
        physical = HarmonicPair()
        bias = PyGASForceModel(
            artifact, config,
            CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc),
            backend=backend, log_dir=log_dir,
        )
        SharedNeighborList.bind({"bias": bias})
        combination = LinearCombinationForceModel(
            {"physical": physical, "bias": bias}, {"physical": 1.0, "bias": 0.75},
        )
        evaluator = ForceEvaluator.from_model(combination)
        sim = Simulation(state, SimulationContext(), 0.0001, [],
                         VelocityVerlet(evaluator), hooks=[bias])

        def observe(current):
            step = current.step_count
            assert bias.runtime.last_step == step
            assert bias.runtime.state["saved_cv_nums"].item() == step // 2
            model_calls = bias.runtime.model_calls
            total = evaluator.compute(current.state, current.conditions, properties)
            for prop in properties:
                cp.testing.assert_array_equal(
                    total[prop], physical.results[prop] + 0.75 * bias.results[prop],
                )
            assert bias.runtime.model_calls == model_calls
            observed.append((step, bias.runtime.current["cv_now"].item(),
                             bias.runtime.current["bias"].item()))

        return sim, bias, observe

    full, full_bias, observe = build_sim(output / "full")
    resumed, resumed_bias, observe_resumed = build_sim(output / "resumed")
    try:
        full.attach(observe)
        report = full.prepare(backend="auto")
        assert report["python_boundaries"]
        assert full_bias.runtime.last_step == full.step_count == 0
        full.run(2)
        checkpoint = save_checkpoint(full, output / "checkpoint.pt", physical_id=PHYSICAL_ID)
        load_checkpoint(resumed, checkpoint, physical_id=PHYSICAL_ID)
        resumed.attach(observe_resumed)
        resumed.run(2)
        full.run(2)

        assert resumed_bias.runtime.last_step == resumed.step_count == 4
        assert resumed_bias.runtime.model_calls == 2
        assert resumed.time == full.time
        for field in ("r", "p", "box"):
            cp.testing.assert_array_equal(getattr(resumed.state, field), getattr(full.state, field))
        for restored, original in ((resumed_bias.runtime.state, full_bias.runtime.state),
                                   (resumed_bias.runtime.current, full_bias.runtime.current)):
            for name, value in original.items():
                torch.testing.assert_close(restored[name], value, rtol=0, atol=0)
        assert (output / "resumed" / "GASCVsteps.txt").read_text().splitlines() == [
            "#! FIELDS step", "3", "4",
        ]
        assert [step for step, *_ in observed] == [1, 2, 3, 4, 3, 4]
        assert observed[2:4] == observed[4:]
        return torch.tensor(observed[:4], dtype=torch.float64)
    finally:
        full.finalize()
        resumed.finalize()


def test_external_pygas_backends_match_and_restart(tmp_path):
    model = PairMetaD().double().eval()
    path = tmp_path / "metad.pt"
    torch.jit.script(model).save(str(path))

    script = _run_parts(model, None, tmp_path / "in-memory")
    eager = _run_parts(model, "eager", tmp_path / "eager")
    serialized = _run_parts(path, "torchscript", tmp_path / "serialized")

    torch.testing.assert_close(eager, script, rtol=0, atol=1e-12)
    torch.testing.assert_close(serialized, script, rtol=0, atol=1e-12)
