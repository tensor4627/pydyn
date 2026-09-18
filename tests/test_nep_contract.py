"""NEP metadata/invalidation checks that perform no GPU allocations or kernels."""
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.forces.base import ForceModel
from pydyn.forces.nep_force import NEPForceModel


def bare_model():
    model = NEPForceModel.__new__(NEPForceModel)
    ForceModel.__init__(model)
    model._bound_state = object()
    model._engine = SimpleNamespace(ptr=123)
    model.symbols = ["Ga", "N"]
    model._metadata = None
    model._configure_cell = None
    model._configure_device_cell = None
    model.type_mapping_count = 0
    model.configuration_count = 0
    return model


def test_invalidation_clears_static_binding_and_preserves_engine():
    model = bare_model()
    engine = model._engine
    model.results["forces"] = object()
    model.invalidate_results()
    assert model.results == {}
    assert model._bound_state is None
    assert model._engine is engine


@pytest.mark.parametrize("cell", [np.zeros((3,3)), np.diag([-1.,1.,1.]),
                                 np.full((3,3), np.nan)])
def test_invalid_cells_rejected_before_native_call(cell):
    model = bare_model()
    state = SimpleNamespace(N=2, box=cell, pbc=np.ones(3), atomic_number=np.array([31,7]))
    with pytest.raises(ValueError, match="cell"):
        model._configure(state)


def test_metadata_mapping_matches_model_element_order():
    model = bare_model()
    captured = {}

    def configure(handle, cell, pbc, types):
        import ctypes
        captured["types"] = list((ctypes.c_int*3).from_address(types))
        return 0

    model._lib = SimpleNamespace(pydyn_nep_configure=configure)
    state = SimpleNamespace(N=3, box=np.eye(3), pbc=np.ones(3), atomic_number=np.array([7,31,7]))
    model._configure(state)
    assert captured["types"] == [1,0,1]
    assert model._bound_state is state


def test_unknown_element_rejected():
    model = bare_model()
    state = SimpleNamespace(N=1, box=np.eye(3), pbc=np.ones(3), atomic_number=np.array([1]))
    with pytest.raises(ValueError, match="elements"):
        model._configure(state)


@pytest.mark.parametrize("cell_only_api", [False, True])
def test_metadata_cache_avoids_species_download_on_npt(cell_only_api, monkeypatch):
    import pydyn.forces.nep_force as module
    model = bare_model()
    calls, downloads = [], []
    model._lib = SimpleNamespace(pydyn_nep_configure=lambda *args: calls.append("full") or 0)
    if cell_only_api:
        model._configure_cell = lambda *args: calls.append("cell") or 0
    state = SimpleNamespace(N=3, box=np.eye(3), pbc=np.ones(3), atomic_number=np.array([7,31,7]))
    monkeypatch.setattr(module.cp, "asnumpy", lambda a: downloads.append(a) or np.asarray(a))
    model._configure(state)
    assert model.type_mapping_count == 1
    downloads.clear()
    model.invalidate_results()
    model._configure(state)
    assert downloads == [] and calls == ["full"]
    state.box *= 1.01
    model._configure(state)
    assert all(a is not state.atomic_number for a in downloads)
    assert calls == ["full", "cell" if cell_only_api else "full"]
    assert model.type_mapping_count == 1
    state.atomic_number[0] = 31
    model._configure(state)
    assert model.type_mapping_count == 2 and calls[-1] == "full"
    state.pbc[2] = 0
    model._configure(state)
    assert model.type_mapping_count == 2
    state.atomic_number[0] = 1
    with pytest.raises(ValueError, match="elements"):
        model._configure(state)
