"""Configuration identity through public force/evaluator construction."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pydyn.forces import (
    FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, EMTForceModel, ForceEvaluator,
    ForceRegistry, HeisenbergForceModel, LinearCombinationForceModel,
    UFMForceModel, UFMParameter,
)
from pydyn.forces.checkpoint import evaluator_graph, evaluator_identity, model_identity
from pydyn.neighbors import SmallCellNeighborList


def test_evaluator_routing_preserves_default_alias_and_spin_parameters():
    atomic = EMTForceModel()
    spin = HeisenbergForceModel(J=0.15, cutoff=3.0)
    evaluator = ForceEvaluator(ForceRegistry(
        {FORCES: atomic, MAGNETIC_ENERGY: spin}, default_model=atomic,
    ))
    identity = evaluator_identity(evaluator)
    fresh_atomic = EMTForceModel()
    fresh_spin = HeisenbergForceModel(J=0.15, cutoff=3.0)
    fresh = ForceEvaluator(ForceRegistry(
        {MAGNETIC_ENERGY: fresh_spin, FORCES: fresh_atomic}, default_model=fresh_atomic,
    ))
    assert evaluator_identity(fresh) == identity

    fresh.registry.register(FORCES, EMTForceModel())
    assert evaluator_identity(fresh) != identity

    fresh.registry.register(FORCES, fresh_atomic)
    fresh_spin.J = 0.2
    assert evaluator_identity(fresh) != identity


def test_nested_provider_identity_is_shared_across_routes_and_hook_slots():
    # Two differently weighted biases may have identical setup but independent history.
    # Use equivalent EMT components to check alias topology without loading optional models.
    left, right = EMTForceModel(), EMTForceModel()
    total = LinearCombinationForceModel({"a": left, "b": right}, {"a": 0.3, "b": 0.7})
    routes = [ForceEvaluator.from_model(total), ForceEvaluator.from_model(left)]
    original = evaluator_graph(routes, [left, right])
    assert evaluator_graph(routes, [right, left]) != original
    routes[1] = ForceEvaluator.from_model(EMTForceModel())
    assert evaluator_graph(routes, [left, right]) != original


def test_composition_identity_detects_order_weights_and_pair_offsets():
    left = EMTForceModel()
    right = UFMForceModel(None, {(13, 13): UFMParameter(1.0, 2.0, 4.0)})
    shifted = UFMForceModel(None, {(13, 13): UFMParameter(1.0, 2.0, 4.0, shifted=True)})
    model = LinearCombinationForceModel({"emt": left, "ufm": right}, {"emt": 0.25, "ufm": 0.75})
    identity = model_identity(model)
    model.set_weights({"emt": 0.75, "ufm": 0.25})
    assert model_identity(model) != identity
    reversed_model = LinearCombinationForceModel(
        {"ufm": right, "emt": left}, {"emt": 0.25, "ufm": 0.75},
    )
    shifted_model = LinearCombinationForceModel(
        {"emt": left, "ufm": shifted}, {"emt": 0.25, "ufm": 0.75},
    )
    assert model_identity(reversed_model) != identity
    assert model_identity(shifted_model) != identity


def test_unregistered_subclass_must_declare_its_own_configuration():
    class MyEMT(EMTForceModel):
        pass

    with pytest.raises(TypeError, match=r"MyEMT requires checkpoint_identity"):
        evaluator_identity(ForceEvaluator.from_model(MyEMT()))

    class DeclaredEMT(EMTForceModel):
        def checkpoint_identity(self):
            return {"parameters": np.array([1.0, 2.0])}

    result = model_identity(DeclaredEMT())
    np.testing.assert_array_equal(result["configuration"]["parameters"], [1.0, 2.0])


def test_torchscript_identity_hashes_loaded_bytes(monkeypatch, tmp_path):
    from pydyn.forces import hotpp_force

    class ScriptedModel:
        def __init__(self):
            self.cutoff = Mock()
            self.cutoff.detach.return_value.cpu.return_value.numpy.return_value = np.array(2.5)

        def cuda(self):
            return self

        def eval(self):
            return self

    loaded = []

    def load(stream):
        loaded.append(stream.read())
        return ScriptedModel()

    monkeypatch.setattr(hotpp_force.torch, "jit", SimpleNamespace(load=load))
    initial = b"initial model"
    updated = b"updated model"
    path = tmp_path / "model.pt"
    renamed = tmp_path / "renamed.pt"
    path.write_bytes(initial)
    renamed.write_bytes(initial)
    neighbors = SmallCellNeighborList(2.5)

    existing = hotpp_force.MiaoForceModel(neighbors, path)
    expected = model_identity(existing)
    path.write_bytes(updated)
    assert model_identity(existing) == expected
    assert model_identity(hotpp_force.MiaoForceModel(neighbors, renamed)) == expected
    assert model_identity(hotpp_force.MiaoForceModel(neighbors, path)) != expected
    assert expected["configuration"]["artifact_sha256"] == sha256(initial).hexdigest()
    assert loaded == [initial, initial, updated]


def test_nep_lazy_engine_loads_fingerprinted_bytes(monkeypatch, tmp_path):
    from pydyn.forces import nep_force

    library = SimpleNamespace(**{
        "pydyn_nep_" + name: Mock() for name in
        ("create", "destroy", "configure", "buffer", "compute", "error")
    })
    monkeypatch.setattr(nep_force.ct, "CDLL", lambda path: library)
    native_input = []
    monkeypatch.setattr(nep_force, "_Engine", lambda lib, path, count, device:
                        native_input.append(Path(path).read_bytes()))

    initial = b"nep4 1 Al\ncutoff 4 3 100 100\n"
    updated = b"nep4 1 Al\ncutoff 5 3 100 100\n"
    path = tmp_path / "nep.txt"
    path.write_bytes(initial)
    shared_lib = tmp_path / "native.so"
    shared_lib.touch()

    existing = nep_force.NEPForceModel(path, library=shared_lib)
    expected = model_identity(existing)
    path.write_bytes(updated)
    newer = nep_force.NEPForceModel(path, library=shared_lib)

    existing._new_engine(4, 0)
    newer._new_engine(4, 0)
    assert native_input == [initial, updated]
    assert expected["configuration"]["artifact_sha256"] == sha256(initial).hexdigest()
    assert model_identity(existing) == expected
    assert model_identity(newer) != expected
