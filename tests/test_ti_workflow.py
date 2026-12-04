"""Portable TI example, Hamiltonian and analysis regressions."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]



def test_ti_window_rejects_a_neighbour_cutoff_that_exceeds_the_cell(tmp_path):
    """The periodic neighbour contract is checked, not assumed."""
    script = ROOT / "examples/dynamics/ti-hotpp-ufm-window/run.py"
    model = tmp_path / "unused.pt"
    model.write_bytes(b"geometry fails before model loading")
    completed = subprocess.run(
        [sys.executable, str(script), "--path", "reference", "--window", "0",
         "--model-file", str(model),
         "--cutoff", "9.0", "--prepare-steps", "0", "--equilibrate-steps", "0",
         "--production-steps", "1"],
        check=False, capture_output=True, text=True, timeout=120,
    )

    assert completed.returncode != 0
    assert "half the" in (completed.stderr + completed.stdout)


def test_ti_window_refuses_to_overwrite_existing_output(tmp_path):
    model = tmp_path / "unused.pt"
    model.write_bytes(b"collision fails before model loading")
    (tmp_path / "reference_win0.json").write_text("old completed window")
    script = ROOT / "examples/dynamics/ti-hotpp-ufm-window/run.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--path", "reference", "--window", "0",
         "--model-file", str(model), "--outdir", str(tmp_path)],
        check=False, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode != 0
    assert "output already exists" in (completed.stderr + completed.stdout)
    assert (tmp_path / "reference_win0.json").read_text() == "old completed window"




def test_ti_integrator_refuses_windows_that_have_not_run(tmp_path):
    """A missing window must be reported, never silently skipped."""
    completed = subprocess.run(
        [sys.executable,
         str(ROOT / "examples/dynamics/ti-hotpp-ufm-window/integrate.py"),
         str(tmp_path)],
        check=False, capture_output=True, text=True, timeout=60,
    )

    assert completed.returncode != 0
    assert "does not exist" in (completed.stderr + completed.stdout)
    assert "still running" in (completed.stderr + completed.stdout)


TI_INTEGRATOR = ROOT / "examples/dynamics/ti-hotpp-ufm-window/integrate.py"


def load_ti_lambda_grid():
    """The example's own grid definition, loaded from the example itself.

    The synthetic windows below must sit on the grid the integrator integrates
    on: it checks every window's recorded lambda against its own definition and
    refuses a mismatch.  Restating the formula here would be a second copy free
    to drift from the first, and the resulting failure would look like a broken
    integrator rather than a stale fixture.
    """
    path = TI_INTEGRATOR.parent / "lambda_grid.py"
    spec = importlib.util.spec_from_file_location("ti_example_lambda_grid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAMBDA_GRID = load_ti_lambda_grid()


def test_lambda_grid_endpoints_are_exact():
    """The integrator checks each window's lambda at an absolute tolerance of
    1e-12, so an endpoint that is merely close to 0 or 1 would make a window
    fail its own consistency check."""
    for grid in LAMBDA_GRID.GRIDS:
        for nwin in (1, 5, 10, 20):
            values = LAMBDA_GRID.lambda_grid(grid, nwin)
            assert values[0] == 0.0
            assert values[-1] == 1.0


def test_lambda_grids_nest_under_doubling():
    """What makes a convergence test possible: the even-indexed points of a 2N
    grid are exactly the N grid, so rerunning at double nwin MEASURES the
    quadrature error instead of merely changing the sum."""
    for grid in LAMBDA_GRID.GRIDS:
        for nwin in (5, 10, 20):
            fine = LAMBDA_GRID.lambda_grid(grid, 2 * nwin)
            coarse = LAMBDA_GRID.lambda_grid(grid, nwin)
            assert fine[::2] == coarse


def test_lambda_grids_increase_and_reject_nonsense():
    for grid in LAMBDA_GRID.GRIDS:
        values = LAMBDA_GRID.lambda_grid(grid, 20)
        assert all(b > a for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError):
        LAMBDA_GRID.lambda_at("bogus", 1, 10)
    with pytest.raises(ValueError):
        LAMBDA_GRID.lambda_at("squared", 11, 10)
    with pytest.raises(ValueError):
        LAMBDA_GRID.lambda_at("squared", 0, 0)


def test_cosine_grid_resolves_the_upper_end_that_squared_does_not():
    """Check panel geometry, not the curvature of any sampled integrand."""
    def panels(grid, nwin):
        values = LAMBDA_GRID.lambda_grid(grid, nwin)
        return [b - a for a, b in zip(values, values[1:])]

    for nwin in (10, 20):
        squared, cosine = panels("squared", nwin), panels("cosine", nwin)
        assert max(cosine) < max(squared)
        # ...and in particular at the upper end, where the coupling path is
        # steepest and the squared grid is at its coarsest.
        assert cosine[-1] < squared[-1] / 5


def test_the_per_path_grid_choice_has_intended_endpoint_resolution():
    """Check the declared grid heuristic, without claiming measured curvature.

    The grid assignment presumes opposite endpoint curvature. This test checks
    panel placement only; it cannot establish where a model's integrand bends.
    """
    for path_name, steep_end in (("reference", 0), ("coupling", -1)):
        grid = LAMBDA_GRID.PATH_GRIDS[path_name]
        assert grid in LAMBDA_GRID.GRIDS
        values = LAMBDA_GRID.lambda_grid(grid, 10)
        widths = [b - a for a, b in zip(values, values[1:])]
        assert widths[steep_end] == min(widths), (
            f"{path_name} is steepest at its "
            f"{'lower' if steep_end == 0 else 'upper'} end but is not finest there"
        )


def write_synthetic_campaign(outdir, consts, known_ends, atoms=216, nwin=5,
                             temperature=2000.0, volume=728.7487920108284):
    """Constant integrands: whatever the integrator returns IS its quadrature.

    A constant `<dH/dlambda>/NkT = c` integrates to exactly `c`, so the only
    thing left to check is the assembly -- the sign each path contributes, the
    units, and the ideal-gas term.  Those are precisely the pieces no internal
    consistency check can see, so they need a case whose answer is known.
    """
    import json

    # Each leg on the grid the example gives it, or the integrator's per-window
    # check will (correctly) reject a window whose recorded lambda is not where
    # this analyser expects it.
    for path_name in ("reference", "coupling"):
        lam = LAMBDA_GRID.lambda_grid(LAMBDA_GRID.PATH_GRIDS[path_name], nwin)
        # 20000 equilibration + 40 production, sampled every 20.  The observer
        # fires on `step_count % 20 == 0`, and the step counter runs through
        # equilibration, so the production samples are exactly 20020 and 20040.
        for index, l in enumerate(lam):
            tag = f"{path_name}_win{index}"
            known_end = known_ends[path_name]
            if path_name == "reference":
                reference = consts[path_name] if known_end == "lambda0" else -consts[path_name]
                target = float("nan")
                energy = (l if known_end == "lambda0" else 1.0 - l) * reference
            else:
                reference = 0.0
                target = consts[path_name] if known_end == "lambda0" else -consts[path_name]
                energy = (l if known_end == "lambda0" else 1.0 - l) * target
            rows = ["\t".join(["step", "time_ps", "lambda", "temperature_K",
                               "potential_energy_eV", "reference_energy_eV",
                               "target_energy_eV", "dH_dlambda_eV"])]
            for step in (20020, 20040):
                rows.append("\t".join([str(step), f"{step * 0.0002:.10g}",
                                       f"{l:.10g}", "1999.5", f"{energy:.16e}",
                                       f"{reference:.16e}", f"{target:.16e}",
                                       f"{consts[path_name]:.16e}"]))
            (outdir / f"{tag}.tsv").write_text("\n".join(rows) + "\n")
            (outdir / f"{tag}.json").write_text(json.dumps({
                "path": path_name, "window": index, "nwin": nwin, "lambda": l,
                "known_end": known_ends[path_name],
                "seed": index + (100 if path_name == "coupling" else 0),
                "atoms": atoms, "volume_A3": volume, "mass_amu": 1.008,
                "structure_sha256": "synthetic-structure",
                "target_model_sha256": "synthetic-target",
                "target_temperature_K": temperature,
                "equilibrate_steps": 20000, "production_steps": 40,
                "sample_every": 20, "dt_ps": 0.0002,
                "reference": {"p": 100.0, "sigma": 0.95, "cutoff": 3.8,
                              "epsilon_eV": 17.2346665, "shifted": True},
            }, indent=2) + "\n")


def run_ti_integrator(outdir, *extra):
    return subprocess.run(
        [sys.executable, str(TI_INTEGRATOR), str(outdir), *extra],
        check=False, capture_output=True, text=True, timeout=120,
    )


def test_ti_integrator_adds_both_paths_when_every_term_is_known_first(tmp_path):
    """The ordinary case: known endpoint at lambda = 0, so both terms ADD.

    Catches the assembly sign, the per-atom and per-kT normalisation, and a
    swapped ideal-gas term in one shot.  F_ideal is checked against the value
    the integrator prints rather than re-derived here, so this stays a test of
    the assembly and not a second copy of the formula.
    """
    import re

    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    completed = run_ti_integrator(outdir)
    assert completed.returncode == 0, completed.stderr
    out = completed.stdout

    atoms, kbt = 216, 8.617333262145e-5 * 2000.0
    expected_ref = 2.0 / atoms / kbt
    expected_cpl = 3.0 / atoms / kbt
    f_ideal = float(re.search(r"F_ideal\s+(-?[\d.]+)", out).group(1))
    f_target = float(re.search(r"F_target\s+(-?[\d.]+)", out).group(1))
    # The integrator prints three decimals, so the comparison is limited by that
    # and not by the arithmetic.  What matters is that adding and subtracting the
    # coupling path differ by 2 * 3.0/(N kT) = 0.161 kT/atom, which is 100x the
    # printing resolution.
    assert f_target == pytest.approx(f_ideal + expected_ref + expected_cpl,
                                     abs=1.5e-3)
    # and the wrong assembly (subtracting the coupling path) is excluded
    assert abs(f_target - (f_ideal + expected_ref - expected_cpl)) > 0.1


def test_ti_integrator_reports_exact_finite_n_canonical_correction(tmp_path):
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"},
                             atoms=1)
    completed = run_ti_integrator(outdir)
    assert completed.returncode == 0, completed.stderr
    assert "omits the exact finite-N correction +1.000000 kT/atom" in completed.stdout


def test_ti_integrator_subtracts_a_path_whose_known_end_is_lambda_one(tmp_path):
    """A path signalling known_end = lambda1 must contribute with a MINUS sign.

    This is the trap the workflow documents: reversing the coupling path is the
    same physics and gives the same integral magnitude, but the sign lives
    outside both integrals, so every quadrature, endpoint and
    cross-implementation check still passes.  Only the recorded direction
    distinguishes the two assemblies.
    """
    import re

    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda1"})
    completed = run_ti_integrator(outdir)
    assert completed.returncode == 0, completed.stderr
    out = completed.stdout

    atoms, kbt = 216, 8.617333262145e-5 * 2000.0
    expected_ref = 2.0 / atoms / kbt
    expected_cpl = 3.0 / atoms / kbt
    f_ideal = float(re.search(r"F_ideal\s+(-?[\d.]+)", out).group(1))
    f_target = float(re.search(r"F_target\s+(-?[\d.]+)", out).group(1))
    # See the note in the previous test: 1.5e-3 is the printed resolution, while
    # the sign itself is worth 2 * 3.0/(N kT) = 0.161 kT/atom.
    assert f_target == pytest.approx(f_ideal + expected_ref - expected_cpl,
                                     abs=1.5e-3)
    assert abs(f_target - (f_ideal + expected_ref + expected_cpl)) > 0.1
    assert "(sign -)" in out


def test_ti_integrator_rejects_a_path_that_mixes_directions(tmp_path):
    """One path must not silently average two different directions together."""
    import json

    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    flipped = outdir / "coupling_win3.json"
    meta = json.loads(flipped.read_text())
    meta["known_end"] = "lambda1"
    flipped.write_text(json.dumps(meta, indent=2))
    data_path = outdir / "coupling_win3.tsv"
    lines = data_path.read_text().splitlines()
    lam = float(meta["lambda"])
    reversed_rows = []
    for line in lines[1:]:
        fields = line.split("\t")
        fields[4] = f"{-3.0 * (1.0 - lam):.16e}"
        fields[6] = "-3.0000000000000000e+00"
        reversed_rows.append("\t".join(fields))
    data_path.write_text("\n".join([lines[0], *reversed_rows]) + "\n")

    completed = run_ti_integrator(outdir)
    assert completed.returncode != 0
    assert "mixes directions" in (completed.stderr + completed.stdout)


@pytest.mark.parametrize("field,value,message", [
    ("step", "20021", "sample steps"),
    ("time_ps", "999", "sample times"),
    ("lambda", "0.8", "sampled lambda"),
    ("potential_energy_eV", "100", "potential_energy_eV"),
    ("dH_dlambda_eV", "100", "dH_dlambda_eV"),
])
def test_ti_integrator_rejects_inconsistent_sample_rows(tmp_path, field, value, message):
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    data_path = outdir / "coupling_win2.tsv"
    lines = data_path.read_text().splitlines()
    columns = lines[0].split("\t")
    row = lines[1].split("\t")
    row[columns.index(field)] = value
    lines[1] = "\t".join(row)
    data_path.write_text("\n".join(lines) + "\n")
    completed = run_ti_integrator(outdir)
    assert completed.returncode != 0
    assert message in (completed.stderr + completed.stdout)


def test_ti_integrator_rejects_unknown_direction(tmp_path):
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    meta_path = outdir / "reference_win0.json"
    meta = json.loads(meta_path.read_text())
    meta["known_end"] = "typo"
    meta_path.write_text(json.dumps(meta) + "\n")
    completed = run_ti_integrator(outdir)
    assert completed.returncode != 0
    assert "invalid known_end" in (completed.stderr + completed.stdout)


@pytest.mark.parametrize("field", ["structure_sha256", "target_model_sha256"])
def test_ti_integrator_rejects_mixed_system_or_model(tmp_path, field):
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    meta_path = outdir / "coupling_win1.json"
    meta = json.loads(meta_path.read_text())
    meta[field] = "different"
    meta_path.write_text(json.dumps(meta) + "\n")
    completed = run_ti_integrator(outdir)
    assert completed.returncode != 0
    assert field in (completed.stderr + completed.stdout)


def test_ti_integrator_rejects_reused_window_seed(tmp_path):
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    meta_path = outdir / "coupling_win1.json"
    meta = json.loads(meta_path.read_text())
    meta["seed"] = 0
    meta_path.write_text(json.dumps(meta) + "\n")
    completed = run_ti_integrator(outdir)
    assert completed.returncode != 0
    assert "duplicate random seed" in (completed.stderr + completed.stdout)


def test_ti_integrator_rejects_an_analysis_temperature_the_windows_did_not_use(tmp_path):
    """Normalising by a temperature the trajectories never ran at is silent."""
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})

    completed = run_ti_integrator(outdir, "--temperature", "2500")
    assert completed.returncode != 0
    assert "analysis requests" in (completed.stderr + completed.stdout)


def test_ti_integrator_counts_samples_from_the_observer_rule(tmp_path):
    """equilibrate_steps need not be a multiple of sample_every.

    The observer fires on `step_count % interval == 0` and the step counter runs
    through equilibration, so the count is not `production_steps // sample_every`.
    Assuming it is rejects a complete run whenever the phases are misaligned.
    """
    import json

    outdir = tmp_path / "campaign"
    outdir.mkdir()
    write_synthetic_campaign(outdir, {"reference": 2.0, "coupling": 3.0},
                             {"reference": "lambda0", "coupling": "lambda0"})
    # equilibrate 25, production 55, sample every 20 -> samples at steps 40, 60
    # and 80, i.e. three of them.  `55 // 20 == 2`, so a count that assumed the
    # phases were aligned would reject this complete series.
    for path_name in ("reference", "coupling"):
        for index in range(6):
            meta_path = outdir / f"{path_name}_win{index}.json"
            meta = json.loads(meta_path.read_text())
            meta["equilibrate_steps"] = 25
            meta["production_steps"] = 55
            meta_path.write_text(json.dumps(meta, indent=2))
            data_path = outdir / f"{path_name}_win{index}.tsv"
            header, first = data_path.read_text().splitlines()[:2]
            tail = first.split("\t")[2:]
            data_path.write_text("\n".join(
                [header]
                + ["\t".join([str(step), f"{step * 0.0002:.10g}"] + tail)
                   for step in (40, 60, 80)]) + "\n")

    completed = run_ti_integrator(outdir)
    assert completed.returncode == 0, completed.stderr






@pytest.mark.parametrize("name", ["run.py", "integrate.py"])
def test_ti_example_help(name):
    completed = subprocess.run([sys.executable, str(TI_INTEGRATOR.parent / name), "--help"],
                               check=False, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "usage:" in completed.stdout


def test_ti_real_hotpp_workflow_in_an_isolated_process(tmp_path):
    model = os.environ.get("PYDYN_TI_TEST_MODEL")
    if not model or not Path(model).is_file():
        pytest.skip("Set PYDYN_TI_TEST_MODEL to an external eager H--He checkpoint")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tests/gpu_checks/ti_windows.py"),
         "--model", model, "--outdir", str(tmp_path)],
        check=False, capture_output=True, text=True, timeout=1200,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "PASS: identical-weight FP64/ASE E/F/virial" in completed.stdout
    assert "PASS: coupling window and both TI paths" in completed.stdout


def load_ti_statistics(monkeypatch):
    monkeypatch.syspath_prepend(str(TI_INTEGRATOR.parent))
    spec = importlib.util.spec_from_file_location('ti_statistics_review', TI_INTEGRATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ti_block_statistics_reject_one_sample(monkeypatch):
    statistics = load_ti_statistics(monkeypatch)
    with pytest.raises(ValueError, match='at least two samples'):
        statistics.block_mean(np.asarray([0.0]), blocks=10)


@pytest.mark.parametrize('path_name', ['reference', 'coupling'])
def test_ti_integrator_refuses_single_sample_window(tmp_path, path_name):
    write_synthetic_campaign(tmp_path, {'reference': 2.0, 'coupling': 3.0},
                             {'reference': 'lambda0', 'coupling': 'lambda0'})
    tag = f'{path_name}_win0'
    meta_path = tmp_path / f'{tag}.json'
    metadata = json.loads(meta_path.read_text())
    metadata['production_steps'] = 20
    meta_path.write_text(json.dumps(metadata))
    series_path = tmp_path / f'{tag}.tsv'
    series_path.write_text('\n'.join(series_path.read_text().splitlines()[:2]) + '\n')
    completed = run_ti_integrator(tmp_path)
    assert completed.returncode != 0
    assert 'at least two samples' in completed.stderr
    assert tag in completed.stderr
    assert 'F_target' not in completed.stdout


@pytest.mark.parametrize('values, blocks, message', [
    ([1.0, 2.0], 1, 'at least two nonempty blocks'),
    ([1.0, float('nan')], 2, 'finite samples'),
    ([1e308, -1e308], 2, 'standard error must be finite'),
])
def test_ti_block_statistics_reject_undefined_error(monkeypatch, values, blocks, message):
    statistics = load_ti_statistics(monkeypatch)
    with pytest.raises(ValueError, match=message):
        statistics.block_mean(np.asarray(values), blocks=blocks)


def test_ti_block_statistics_two_samples_have_defined_error(monkeypatch):
    statistics = load_ti_statistics(monkeypatch)
    mean, sem = statistics.block_mean(np.asarray([1.0, 3.0]), blocks=10)
    assert mean == pytest.approx(2.0)
    assert sem == pytest.approx(1.0)
