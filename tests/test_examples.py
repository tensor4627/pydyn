"""Smoke tests for example command-line interfaces."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.io import read


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    [
        "examples/hotpp_dynamics.py",
        "examples/minimize/atomic-fire/run.py",
        "examples/minimize/spin-fire-vse2/run.py",
        "examples/minimize/spin-fire-vse2/convert.py",
        "examples/dynamics/nvt-nhc-hotpp-carbon/run.py",
        "examples/dynamics/npt-emt-3d-hydro/run.py",
        "examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py",
        "examples/spin/llg-vse2/run.py",
        "examples/spin/heisenberg-smoke/run.py",
        "examples/spin/tspin-harmonic/run.py",
        "examples/spin/tspin-nvt/run.py",
        "examples/spin/tspin-nvt-vse2/run.py",
        "examples/spin/tspin-nvt-landau-heisenberg/run.py",
        "examples/spin/mc-landau-heisenberg/run.py",
        "examples/spin/mc-heisenberg-spirit-paper/run.py",
        "examples/spin/tspin-mc-hybrid/run.py",
    ],
)
def test_example_help(script):
    """Examples should expose argparse help without running simulations."""
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "usage:" in completed.stdout


def test_examples_use_run_py_as_primary_entrypoint():
    """Formal examples should use run.py instead of go.py."""
    assert not list((ROOT / "examples").glob("**/go.py"))


def test_tspin_nvt_vse2_real_model_smoke():
    """Run one real-model step and require all stability invariants."""
    script = ROOT / "examples/spin/tspin-nvt-vse2/run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--steps",
            "1",
            "--repeat",
            "5",
            "--log-interval",
            "1",
            "--seed",
            "20260903",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Numerically stable: True" in completed.stdout
    assert "Inactive sites exact zero: True" in completed.stdout
    assert "Atomic coordinates fixed: True" in completed.stdout


def test_tspin_nvt_vse2_distinguishes_order_from_easy_plane():
    """A collinear out-of-plane state is ferro, but not in-plane ferro."""
    script = ROOT / "examples/spin/tspin-nvt-vse2/run.py"
    spec = importlib.util.spec_from_file_location("tspin_nvt_vse2", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.classify_order(0.95, 0.20, 0.90) == (True, False)


def test_tspin_nvt_vse2_reconstructs_safe_pristine_cell():
    """Lock the asset-derived basis and CUDA cutoff geometry."""
    script = ROOT / "examples/spin/tspin-nvt-vse2/run.py"
    spec = importlib.util.spec_from_file_location("tspin_nvt_vse2", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = read(module.ASSETS_DIR / "VSe2.traj")

    atoms = module.build_supercell(6, source)
    numbers = atoms.get_atomic_numbers()
    scaled = atoms.get_scaled_positions(wrap=True)
    box = np.asarray(atoms.cell)
    areas = np.asarray(
        [
            np.linalg.norm(np.cross(box[1], box[2])),
            np.linalg.norm(np.cross(box[2], box[0])),
            np.linalg.norm(np.cross(box[0], box[1])),
        ]
    )
    heights = atoms.get_volume() / areas

    assert len(atoms) == 108
    assert np.count_nonzero(numbers == 23) == 36
    assert np.count_nonzero(numbers == 34) == 72
    np.testing.assert_allclose(
        box,
        np.asarray(source.cell) * [[0.2], [0.2], [1.0]],
    )
    np.testing.assert_allclose(scaled[numbers == 23, 2], 0.5)
    np.testing.assert_allclose(
        np.unique(np.round(scaled[numbers == 34, 2], 8)),
        [0.41989759, 0.58010241],
    )
    assert np.all(heights >= 12.0)


def load_tspin_landau_heisenberg_example():
    """Import the Landau--Heisenberg validation without running its CLI."""
    script = ROOT / "examples/spin/tspin-nvt-landau-heisenberg/run.py"
    spec = importlib.util.spec_from_file_location(
        "tspin_nvt_landau_heisenberg",
        script,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tspin_nvt_landau_heisenberg_reference_values():
    """Catch wrong coordination or published critical-coupling conversion."""
    module = load_tspin_landau_heisenberg_example()

    assert module.ground_state_magnitude(0.7, 0.4, 0.25, 6) == pytest.approx(
        np.sqrt(2.0)
    )
    assert module.HEISENBERG_REDUCED_TC == pytest.approx(1.44292890)


def test_tspin_nvt_landau_heisenberg_separates_layer_dynamics(monkeypatch):
    """Keep the two layers' inertia and thermostat timescales independent."""
    module = load_tspin_landau_heisenberg_example()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--ground-inertia",
            "0.02",
            "--critical-inertia",
            "0.0002",
            "--ground-t-tau",
            "0.12",
            "--critical-t-tau",
            "0.05",
        ],
    )

    args = module.parse_args()

    assert args.ground_inertia == pytest.approx(0.02)
    assert args.critical_inertia == pytest.approx(0.0002)
    assert args.ground_t_tau == pytest.approx(0.12)
    assert args.critical_t_tau == pytest.approx(0.05)


def test_tspin_nvt_landau_heisenberg_fixes_validation_timestep(monkeypatch):
    """The reference result must not silently use a different timestep."""
    module = load_tspin_landau_heisenberg_example()
    monkeypatch.setattr(sys, "argv", ["run.py", "--dt", "0.002"])

    with pytest.raises(SystemExit):
        module.parse_args()

    monkeypatch.setattr(sys, "argv", ["run.py"])
    assert module.parse_args().dt == pytest.approx(0.001)


def test_tspin_nvt_landau_heisenberg_builds_simple_cubic_lattice():
    """Catch a lattice that does not have six nearest neighbors per site."""
    module = load_tspin_landau_heisenberg_example()

    atoms = module.build_simple_cubic(4, 2.0)

    assert len(atoms) == 64
    np.testing.assert_allclose(atoms.cell, np.eye(3) * 8.0)
    assert np.all(atoms.pbc)


def test_tspin_nvt_landau_heisenberg_builds_unique_periodic_pairs():
    """Catch missing, duplicate, or directed simple-cubic exchange bonds."""
    module = load_tspin_landau_heisenberg_example()

    idx_i, idx_j = module.simple_cubic_pairs(4)
    degree = np.bincount(
        np.concatenate([idx_i, idx_j]),
        minlength=4**3,
    )

    assert idx_i.shape == (3 * 4**3,)
    assert idx_j.shape == (3 * 4**3,)
    assert len(set(zip(idx_i.tolist(), idx_j.tolist()))) == 3 * 4**3
    np.testing.assert_array_equal(degree, 6)


def test_tspin_nvt_landau_heisenberg_summarizes_binder_and_thermodynamics():
    """Catch incorrect normalization of phase-transition observables."""
    module = load_tspin_landau_heisenberg_example()

    summary = module.summarize_samples(
        magnetization_squared=[1.0, 0.25],
        energies=[-2.0, -1.0],
        n_sites=8,
        kbt=0.5,
    )

    assert summary["magnetization_squared"] == pytest.approx(0.625)
    assert summary["binder"] == pytest.approx(0.5466666666666666)
    assert summary["susceptibility"] == pytest.approx(10.0)
    assert summary["energy_per_site"] == pytest.approx(-0.1875)
    assert summary["specific_heat_per_site"] == pytest.approx(0.125)


def test_tspin_nvt_landau_heisenberg_interpolates_binder_crossing():
    """Catch an incorrect phase-boundary interpolation between size curves."""
    module = load_tspin_landau_heisenberg_example()
    rows = [
        {"size": 6, "reduced_temperature": 1.30, "binder": 0.64},
        {"size": 6, "reduced_temperature": 1.45, "binder": 0.61},
        {"size": 6, "reduced_temperature": 1.60, "binder": 0.55},
        {"size": 8, "reduced_temperature": 1.30, "binder": 0.65},
        {"size": 8, "reduced_temperature": 1.45, "binder": 0.60},
        {"size": 8, "reduced_temperature": 1.60, "binder": 0.50},
    ]

    crossings = module.estimate_binder_crossings(rows)

    assert crossings == [(6, 8, pytest.approx(1.375))]


def test_tspin_nvt_landau_heisenberg_requires_every_adjacent_size_crossing():
    """Do not pass a three-size benchmark when one crossing is missing."""
    module = load_tspin_landau_heisenberg_example()

    assert module.binder_crossings_consistent(
        crossings=[(6, 8, module.HEISENBERG_REDUCED_TC)],
        sizes=[6, 8, 10],
    ) is False
    assert module.binder_crossings_consistent(
        crossings=[
            (6, 8, module.HEISENBERG_REDUCED_TC),
            (8, 10, module.HEISENBERG_REDUCED_TC * 1.05),
        ],
        sizes=[6, 8, 10],
    ) is True


def test_tspin_nvt_landau_heisenberg_rejects_broad_moment_lengths():
    """A mean moment of one does not by itself imply fixed-length spins."""
    module = load_tspin_landau_heisenberg_example()
    broad = [{"local_norm_mean": 1.0, "local_norm_rms_deviation": 0.2}]
    narrow = [{"local_norm_mean": 1.0, "local_norm_rms_deviation": 0.02}]

    assert module.fixed_length_approximation(broad) is False
    assert module.fixed_length_approximation(narrow) is True


def test_tspin_nvt_landau_heisenberg_aggregates_norm_rms_over_sites_and_time():
    """Calculate the fixed-length metric over every site and sample."""
    module = load_tspin_landau_heisenberg_example()
    norm_samples = [np.array([0.5, 1.5]), np.array([1.0, 1.0])]
    sample_mean_squares = [
        module.mean_squared_local_norm_deviation(norms)
        for norms in norm_samples
    ]

    assert module.local_norm_rms_deviation(sample_mean_squares) == pytest.approx(
        np.sqrt(0.125)
    )


def test_tspin_nvt_landau_heisenberg_bounds_extended_energy_drift():
    """Scale numerical drift by the extensive thermal-energy scale."""
    module = load_tspin_landau_heisenberg_example()

    assert module.extended_energy_drift_is_small(0.049, 10, 0.1) is True
    assert module.extended_energy_drift_is_small(0.051, 10, 0.1) is False


def test_tspin_nvt_landau_heisenberg_cli_smoke():
    """Run both validation layers through the real TSPIN NVT stack."""
    script = ROOT / "examples/spin/tspin-nvt-landau-heisenberg/run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ground-size",
            "4",
            "--ground-steps",
            "1",
            "--sizes",
            "4",
            "--reduced-temperatures",
            "1.4429289",
            "--burn-in",
            "0",
            "--sample-steps",
            "1",
            "--sample-interval",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Analytic ground-state magnitude:" in completed.stdout
    assert "Numerical integrity passed: True" in completed.stdout


@pytest.mark.parametrize("mode", ["soft", "fixed"])
def test_mc_landau_heisenberg_cli_smoke(mode):
    """Run short standalone MC trajectories through both proposal geometries."""
    script = ROOT / "examples/spin/mc-landau-heisenberg/run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            mode,
            "--temperature",
            "500",
            "--size",
            "3",
            "--burn-in-sweeps",
            "2",
            "--sample-sweeps",
            "3",
            "--sample-interval",
            "1",
            "--seed",
            "20260904",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Acceptance rate:" in completed.stdout
    assert "Fixed-length invariant:" in completed.stdout
    assert "Inactive norm: 0.000000e+00" in completed.stdout
    assert "Atomic-coordinate change: 0.000000e+00" in completed.stdout


def load_mc_landau_heisenberg_example():
    script = ROOT / "examples/spin/mc-landau-heisenberg/run.py"
    spec = importlib.util.spec_from_file_location(
        "mc_landau_heisenberg", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mc_landau_heisenberg_block_standard_error_uses_independent_blocks():
    module = load_mc_landau_heisenberg_example()

    mean, standard_error, count = module.mean_and_standard_error(
        [1.0, 3.0, 5.0, 7.0], block_size=2
    )

    assert mean == pytest.approx(4.0)
    assert standard_error == pytest.approx(2.0)
    assert count == 2


def load_mc_spirit_paper_example():
    script = ROOT / "examples/spin/mc-heisenberg-spirit-paper/run.py"
    spec = importlib.util.spec_from_file_location(
        "mc_heisenberg_spirit_paper", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mc_spirit_paper_summarizes_fluctuation_observables():
    """Catch missing extensive factors or raw-moment Binder normalization."""
    module = load_mc_spirit_paper_example()

    summary = module.summarize_samples(
        magnetizations=[1.0, 0.5],
        energies=[-4.0, -2.0],
        n_sites=8,
        kbt=0.5,
    )

    assert summary["magnetization"] == pytest.approx(0.75)
    assert summary["magnetization_squared"] == pytest.approx(0.625)
    assert summary["binder"] == pytest.approx(0.5466666666666666)
    assert summary["susceptibility"] == pytest.approx(1.0)
    assert summary["energy_per_site"] == pytest.approx(-0.375)
    assert summary["specific_heat_per_site"] == pytest.approx(0.5)


def test_mc_spirit_paper_blocks_keep_two_samples_for_fluctuations():
    """Do not erase susceptibility and heat capacity with one-sample blocks."""
    module = load_mc_spirit_paper_example()

    blocks = module.block_summaries(
        magnetizations=[1.0, 0.5, 1.0, 0.5],
        energies=[-4.0, -2.0, -4.0, -2.0],
        n_sites=8,
        kbt=0.5,
    )
    aggregate = module.aggregate_block_summaries(blocks)

    assert len(blocks) == 2
    assert aggregate["susceptibility"] == pytest.approx(1.0)
    assert aggregate["specific_heat_per_site"] == pytest.approx(0.5)


def test_mc_spirit_paper_interpolates_adjacent_binder_crossings():
    """Catch a crossing computed from unrelated sizes or without interpolation."""
    module = load_mc_spirit_paper_example()
    rows = [
        {"size": 10, "temperature": 16.0, "binder": 0.61},
        {"size": 10, "temperature": 17.0, "binder": 0.57},
        {"size": 15, "temperature": 16.0, "binder": 0.60},
        {"size": 15, "temperature": 17.0, "binder": 0.58},
        {"size": 20, "temperature": 16.0, "binder": 0.59},
        {"size": 20, "temperature": 17.0, "binder": 0.595},
    ]

    crossings = module.estimate_binder_crossings(rows)

    assert crossings == [
        (10, 15, pytest.approx(16.5)),
        (15, 20, pytest.approx(16.4)),
    ]


def test_mc_spirit_paper_selects_crossing_nearest_reference_temperature():
    """Do not select a noisy low-temperature crossing before the critical one."""
    module = load_mc_spirit_paper_example()
    rows = [
        {"size": 10, "temperature": temperature, "binder": 0.60}
        for temperature in (14.0, 15.0, 16.0, 17.0)
    ] + [
        {"size": 15, "temperature": 14.0, "binder": 0.59},
        {"size": 15, "temperature": 15.0, "binder": 0.61},
        {"size": 15, "temperature": 16.0, "binder": 0.59},
        {"size": 15, "temperature": 17.0, "binder": 0.61},
    ]

    crossings = module.estimate_binder_crossings(rows)

    assert crossings == [(10, 15, pytest.approx(16.5))]


def test_mc_spirit_paper_checks_reference_energy_and_local_delta():
    """Catch the wrong exchange sign, bond multiplicity, or single-spin delta."""
    module = load_mc_spirit_paper_example()

    checks = module.reference_energy_checks(size=3)

    assert checks["ground_energy_per_site"] == pytest.approx(-0.003)
    assert checks["expected_single_spin_delta"] == pytest.approx(0.006)
    assert checks["local_single_spin_delta"] == pytest.approx(0.006)
    assert checks["full_single_spin_delta"] == pytest.approx(0.006)
    assert checks["restoration_error"] == 0.0


def test_mc_spirit_paper_checkerboard_preserves_physical_invariants():
    """Catch non-unit spins, coordinate writes, or a drifting energy cache."""
    module = load_mc_spirit_paper_example()

    chain = module.run_chain(
        size=4,
        temperature=16.5,
        burn_in=1,
        sample_sweeps=2,
        sample_interval=1,
        seed=7,
        theta_max=1.0,
        engine="checkerboard",
    )

    assert chain["maximum_length_error"] < 2e-12
    assert chain["energy_cache_error"] < 1e-12
    assert chain["atomic_change"] == 0.0
    assert 0.0 <= chain["acceptance"] <= 1.0
    assert len(chain["blocks"]) == 1


def test_mc_spirit_paper_fit_recovers_reference_power_law():
    """Catch a critical fit that swaps Tc and exponent or uses points above Tc."""
    module = load_mc_spirit_paper_example()
    temperatures = np.asarray([5.0, 8.0, 11.0, 13.0, 15.0])
    magnetizations = 0.92 * (1.0 - temperatures / 16.6) ** 0.33

    fit = module.fit_critical_magnetization(temperatures, magnetizations)

    assert fit["critical_temperature"] == pytest.approx(16.6, rel=1e-5)
    assert fit["exponent"] == pytest.approx(0.33, rel=1e-5)
    assert fit["amplitude"] == pytest.approx(0.92, rel=1e-5)


def test_mc_spirit_paper_requires_all_adjacent_size_crossings():
    """Do not label a multi-size paper comparison as passed with missing data."""
    module = load_mc_spirit_paper_example()

    assessment = module.assess_paper_comparison(
        sizes=[10, 15, 20],
        crossings=[(10, 15, 16.5)],
        critical_fit={
            "critical_temperature": 16.6,
            "exponent": 0.33,
            "amplitude": 1.0,
        },
        maximum_length_error=1e-14,
    )

    assert assessment["status"] == "inconclusive"
    assert assessment["crossings_complete"] is False
    assert assessment["passed"] is False


def test_mc_spirit_paper_single_size_assessment_uses_critical_fit():
    """Allow an L=30 curve check without claiming a Binder-size crossing."""
    module = load_mc_spirit_paper_example()

    assessment = module.assess_paper_comparison(
        sizes=[30],
        crossings=[],
        critical_fit={
            "critical_temperature": 16.6,
            "exponent": 0.33,
            "amplitude": 1.0,
        },
        maximum_length_error=1e-14,
    )

    assert assessment["mode"] == "single_size_critical_fit"
    assert assessment["crossings_complete"] is False
    assert assessment["status"] == "passed"
    assert assessment["passed"] is True


def test_mc_spirit_paper_cli_smoke_is_numerically_valid_but_inconclusive():
    """Exercise the real fixed-length MC stack without claiming a size crossing."""
    script = ROOT / "examples/spin/mc-heisenberg-spirit-paper/run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sizes",
            "3",
            "--temperatures",
            "16.5",
            "--burn-in-sweeps",
            "0",
            "--sample-sweeps",
            "1",
            "--sample-interval",
            "1",
            "--seeds",
            "7",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Spirit paper reference: Tc=16.71 K" in completed.stdout
    assert "Fixed-length invariant: True" in completed.stdout
    assert "Paper comparison status: inconclusive" in completed.stdout


def test_mc_spirit_paper_cli_selects_checkerboard_engine(tmp_path):
    """Catch an accelerator flag that silently runs the generic sampler."""
    script = ROOT / "examples/spin/mc-heisenberg-spirit-paper/run.py"
    output = tmp_path / "checkerboard.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--engine",
            "checkerboard",
            "--sizes",
            "4",
            "--temperatures",
            "16.5",
            "--burn-in-sweeps",
            "0",
            "--sample-sweeps",
            "1",
            "--sample-interval",
            "1",
            "--seeds",
            "7",
            "--output-json",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["parameters"]["engine"] == "checkerboard"


def test_tspin_mc_hybrid_cli_smoke():
    script = ROOT / "examples/spin/tspin-mc-hybrid/run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--steps",
            "3",
            "--dt",
            "0.001",
            "--interval",
            "2",
            "--attempts",
            "3",
            "--temperature",
            "300",
            "--seed",
            "20260904",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "MD steps: 3" in completed.stdout
    assert "Physical time: 3.000000e-03 ps" in completed.stdout
    assert "MC attempts: 3" in completed.stdout
    assert "Inactive exact zero: True" in completed.stdout
    assert "Maximum atomic-coordinate change: 0.000000e+00" in completed.stdout
    assert "All spin/pi/NHC arrays finite: True" in completed.stdout


def test_hotpp_graphite_npt_uses_barostat_damping_around_1000_timesteps():
    """The graphite NPT example should use a conservative Pdamp default."""
    script = ROOT / "examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py"
    spec = importlib.util.spec_from_file_location("hotpp_graphite_npt_go", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DEFAULT_P_TAU == pytest.approx(1000.0 * module.DT)
