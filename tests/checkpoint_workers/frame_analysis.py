"""Read the simulation frame in a process without the simulation stack."""
from pathlib import Path
import sys

import numpy as np


def main(directory):
    # Analysis of a copied checkpoint requires neither the lab's custom force nor CUDA.
    for module in ("cupy", "torch", "pydyn.forces", "pydyn.dynamics", "pydyn.minimize",
                   "tests.checkpoint_workers.physical_state", "ase"):
        sys.modules[module] = None
    from pydyn.checkpoint import read_checkpoint_frame

    frame = read_checkpoint_frame(directory / "checkpoint.npz")
    assert frame.step == 2
    with np.load(directory / "expected.npz", allow_pickle=False) as expected:
        for name in expected.files:
            value = getattr(frame, name)
            assert isinstance(value, np.ndarray), name
            np.testing.assert_array_equal(value, expected[name], err_msg=name)
        if "momenta" in expected.files:
            np.testing.assert_array_equal(frame.velocities, expected["momenta"] / expected["masses"][:, None])
        else:
            assert frame.momenta is None and frame.velocities is None

    # A workstation that also has ASE can export the same frame using ASE units.
    del sys.modules["ase"]
    from ase import units
    from ase.io import read, write

    atoms = frame.to_atoms()
    np.testing.assert_array_equal(atoms.numbers, frame.atomic_numbers)
    np.testing.assert_array_equal(atoms.positions, frame.positions)
    np.testing.assert_array_equal(atoms.get_masses(), frame.masses)
    np.testing.assert_array_equal(atoms.pbc, frame.pbc)
    np.testing.assert_array_equal(atoms.cell.array, frame.cell)
    if frame.velocities is None:
        assert not atoms.has("momenta")
    else:
        assert atoms.has("momenta")
        np.testing.assert_allclose(atoms.get_velocities() * (1000 * units.fs), frame.velocities, rtol=1e-14)

    structure_file = directory / "frame.extxyz"
    write(structure_file, atoms)
    exported = read(structure_file)
    np.testing.assert_array_equal(exported.numbers, frame.atomic_numbers)
    np.testing.assert_array_equal(exported.pbc, frame.pbc)
    # Per-atom float columns in ASE extxyz are printed to eight decimal places.
    np.testing.assert_allclose(exported.positions, frame.positions, rtol=0, atol=1e-8)
    np.testing.assert_allclose(exported.cell.array, frame.cell, rtol=0, atol=1e-8)
    np.testing.assert_allclose(exported.get_masses(), frame.masses, rtol=0, atol=1e-8)
    if frame.velocities is None:
        assert not exported.has("momenta")
    else:
        assert exported.has("momenta")
        np.testing.assert_allclose(exported.get_velocities() * (1000 * units.fs),
                                   frame.velocities, rtol=0, atol=1e-8)
    atoms.translate([1., 0., 0.])
    assert not np.array_equal(atoms.positions, frame.positions)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
