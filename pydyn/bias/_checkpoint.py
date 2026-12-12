"""Explain the call change from legacy paired to pyGAS full-step checkpoints."""

from . import _load_pygas


def save_checkpoint(sim, path, *legacy_args, physical_id):
    if legacy_args:
        raise TypeError(
            "Use pygas.pydyn.save_checkpoint(sim, path, physical_id=...). Each bias "
            "is found in Simulation.hooks. The output is one full-step checkpoint file."
        )
    return _load_pygas("pygas.pydyn").save_checkpoint(sim, path, physical_id=physical_id)


def load_checkpoint(sim, path, *legacy_args, physical_id):
    if legacy_args:
        raise TypeError(
            "Use pygas.pydyn.load_checkpoint(sim, path, physical_id=...) with a fresh "
            "simulation and initializer=[]. For an old paired checkpoint, restore it "
            "with the PyDyn/pyGAS revision that wrote it."
        )
    return _load_pygas("pygas.pydyn").load_checkpoint(sim, path, physical_id=physical_id)
