"""Explicit image vectors versus GPUMD's internally constructed neighbors."""
import os
from pathlib import Path
import cupy as cp
import numpy as np
import pytest
from ase.build import bulk
from pydyn import State, NEPForceModel
from pydyn.neighbors import SharedNeighborList


@pytest.mark.parametrize("repeat", [1, 2, 4])
@pytest.mark.parametrize("candidate_api", [False, True])
def test_pydyn_neighbors_match_native(repeat, candidate_api):
    model,library = os.getenv("PYDYN_NEP_MODEL"), os.getenv("PYDYN_NEP_LIBRARY")
    if not model or not library: pytest.skip("set NEP Ga/N model and rebuilt library")
    try: external = NEPForceModel(model, library=library, neighbor_backend="pydyn")
    except ValueError as e:
        if "Rebuild" in str(e): pytest.skip(str(e))
        raise
    reference = NEPForceModel(model, library=library, neighbor_backend="gpumd")
    if candidate_api and external._candidates is None:
        pytest.skip("rebuild the library for candidate CSR")
    if not candidate_api:
        external._candidates = None  # exercise the older-library fallback
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat)
    atoms.positions += np.random.default_rng(13).normal(0,.012,atoms.positions.shape)
    state = State().from_atoms(atoms)
    for stage in range(4):
        if stage == 1:
            deformation = cp.asarray([[1.,.07,0.],[.02,1.,.03],[0.,0.,.97]])
            state.r = state.r @ deformation; state.box = state.box @ deformation
        elif stage == 2:
            state.r[0] += 3*state.box[0]
        elif stage == 3:
            state.pbc[2] = False
        external.compute(state)
        reference.compute(state)
        assert abs(float(external.results['potential_energy']-reference.results['potential_energy'])) / state.N < 2e-5
        cp.testing.assert_allclose(external.results['forces'], reference.results['forces'], rtol=0, atol=3e-4)
        cp.testing.assert_allclose(external.results['virial']/state.N, reference.results['virial']/state.N, rtol=0, atol=3e-5)
    assert external.type_mapping_count == 1
    assert external.configuration_count == 1


@pytest.mark.parametrize("variant", ["zbl", "typewise", "empty"])
def test_external_variants_and_species_updates(variant, tmp_path):
    model, library = os.getenv("PYDYN_NEP_MODEL"), os.getenv("PYDYN_NEP_LIBRARY")
    if not model or not library:
        pytest.skip("set NEP Ga/N model and rebuilt library")
    # Derived files exercise interface paths, not fitted-potential accuracy.
    lines = Path(model).read_text().splitlines()
    if variant == "zbl":
        lines[0] = lines[0].replace("nep4 ", "nep4_zbl ")
        lines.insert(1, "zbl 1.0 3.0")
    elif variant == "typewise":
        k = next(k for k,line in enumerate(lines) if line.startswith("cutoff "))
        lines[k] = "cutoff 5.0 3.5 4.5 3.0 128 128"
    path = tmp_path / "variant.txt"
    path.write_text("\n".join(lines)+"\n")
    external = NEPForceModel(path, library=library, neighbor_backend="pydyn")
    reference = NEPForceModel(path, library=library, neighbor_backend="gpumd")
    atoms = bulk("GaN", "zincblende", a=4.5, cubic=True)
    if variant == "empty":
        atoms = atoms[:2]
        atoms.set_cell([40.,40.,40.])
        atoms.positions[:] = [[0,0,0], [15,15,15]]
    state = State().from_atoms(atoms)
    for stage in range(2):
        if stage:
            state.atomic_number[:] = state.atomic_number[::-1].copy()
        external.compute(state); reference.compute(state)
        for name in ("potential_energy", "forces", "virial"):
            cp.testing.assert_allclose(external.results[name], reference.results[name], rtol=2e-5, atol=5e-4)
    assert external.type_mapping_count == 2


def test_two_nep_providers_share_geometry_and_csr():
    model, library = os.getenv("PYDYN_NEP_MODEL"), os.getenv("PYDYN_NEP_LIBRARY")
    if not model or not library:
        pytest.skip("set NEP Ga/N model and rebuilt library")
    a, b, reference = [NEPForceModel(model, library=library, neighbor_backend="pydyn")
                       for _ in range(3)]
    service = SharedNeighborList.bind({"a":a, "b":b})
    for repeat in (1, 2):  # atom-count changes must discard cached topology/CSR
        state = State().from_atoms(bulk("GaN", "zincblende", a=4.5, cubic=True).repeat(repeat))
        for provider in (a, b, reference):
            provider.compute(state)
        if a._candidates is not None:
            assert service._all is None  # NEP alone never requests a filtered view
        for name in ("potential_energy", "forces", "virial"):
            cp.testing.assert_allclose(a.results[name], reference.results[name], rtol=1e-6, atol=1e-5)
            cp.testing.assert_allclose(b.results[name], reference.results[name], rtol=1e-6, atol=1e-5)
        assert a.neighbor_list.find_csr(state) is b.neighbor_list.find_csr(state)
    assert service.geometry_count == 2
    assert service.rebuild_count == 2


@pytest.mark.parametrize('shared', [False, True])
def test_candidates_match_filtered_path_through_cutoff_crossings(shared):
    from ase import Atoms
    model, library = os.getenv('PYDYN_NEP_MODEL'), os.getenv('PYDYN_NEP_LIBRARY')
    if not model or not library: pytest.skip('set NEP Ga/N model and rebuilt library')
    fast = NEPForceModel(model, library=library, neighbor_backend='pydyn')
    if fast._candidates is None: pytest.skip('rebuild for candidate CSR')
    filtered = NEPForceModel(model, library=library, neighbor_backend='pydyn')
    filtered._candidates = None
    native = NEPForceModel(model, library=library, neighbor_backend='gpumd')
    if shared:
        service = SharedNeighborList({'nep':fast.neighbor_cutoff, 'larger':fast.cutoff+2.}, skin=.3)
        fast.neighbor_list = service.view('nep')
    state = State().from_atoms(Atoms('GaN', positions=[[0,0,0], [fast.cutoff+.02,0,0]],
                                    cell=[30,30,30], pbc=True))
    for distance in (fast.cutoff+.02, fast.cutoff-1e-6, fast.cutoff,
                     fast.cutoff+.001, fast.cutoff-.02):
        state.r[1,0] = distance
        for provider in (fast, filtered, native): provider.compute(state)
        for name in ('potential_energy', 'forces', 'virial'):
            cp.testing.assert_array_equal(fast.results[name], filtered.results[name])
            cp.testing.assert_allclose(fast.results[name], native.results[name], rtol=0, atol=3e-5)
    master = service._master if shared else fast.neighbor_list
    assert master.rebuild_count == 1


def test_candidate_image_arithmetic_matches_filtered_with_changing_cell():
    model, library = os.getenv('PYDYN_NEP_MODEL'), os.getenv('PYDYN_NEP_LIBRARY')
    if not model or not library: pytest.skip('set NEP Ga/N model and rebuilt library')
    fast = NEPForceModel(model, library=library, neighbor_backend='pydyn')
    if fast._candidates is None: pytest.skip('rebuild for candidate CSR')
    filtered = NEPForceModel(model, library=library, neighbor_backend='pydyn')
    filtered._candidates = None
    state = State().from_atoms(bulk('GaN', 'zincblende', a=4.5, cubic=True))
    strain = cp.asarray([[1., .002, .001], [.001, .999, -.001], [0., .001, 1.001]])
    for step in range(8):
        state.r = state.r @ strain; state.box = state.box @ strain
        state.r[-1, 0] += .001
        if step == 3: state.r[0] += 3*state.box[1]
        if step == 5: state.pbc[2] = False
        fast.compute(state); filtered.compute(state)
        for name in ('potential_energy', 'forces', 'virial'):
            cp.testing.assert_array_equal(fast.results[name], filtered.results[name])
