"""CPU checks for the H-He example's split-run controls and output schedule."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples/dynamics/npt-hotpp-hhe/run.py"
spec = importlib.util.spec_from_file_location("hhe_example", SCRIPT)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def fresh(tmp_path):
    return ["--outdir", str(tmp_path), "--model", str(SCRIPT), "--structure", str(SCRIPT),
            "--temperature-K", "6000", "--pressure-GPa", "100",
            "--equil-steps", "23", "--production-steps", "40"]


def test_cadence_survives_arbitrary_resume_and_phase_boundaries(tmp_path):
    args = example.options(fresh(tmp_path) + ["--log-every", "10", "--traj-every", "15",
                                             "--checkpoint-every", "20"])
    assert args.dt_fs == 0.1 and args.inline_radial and args.compensated
    assert example.next_step(20, args, 63) == 23
    assert example.next_step(23, args, 63) == 33
    assert example.next_step(29, args, 63) == 33
    assert example.next_step(33, args, 63) == 38
    assert example.next_step(38, args, 63) == 40
    assert example.next_step(40, args, 41) == 41
    assert example.next_step(60, args, 63) == 63


@pytest.mark.parametrize("flag,value", [("--dt-fs", "0"), ("--temperature-K", "nan"),
                                        ("--pressure-GPa", "inf"), ("--max-steps", "-1"),
                                        ("--traj-every", "0"), ("--equil-steps", "-1")])
def test_invalid_settings(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        example.options(fresh(tmp_path) + [flag, value])


def test_resume_allows_capacity_change_but_preserves_physics_and_phase(tmp_path, monkeypatch):
    import pydyn.checkpoint

    args = example.options(fresh(tmp_path))
    saved = {k: v for k, v in vars(args).items()
             if k not in ("outdir", "resume", "max_steps", "stop_after_equil")}
    (tmp_path / "config.json").write_text(json.dumps(saved, default=str), encoding="utf8")
    (tmp_path / "latest.npz").touch()
    resume = ["--resume", "--outdir", str(tmp_path)]
    other = example.options(resume + ["--edge-capacity", "400000", "--production-steps", "80"])
    assert (other.edge_capacity, other.equil_steps, other.production_steps) == (400000, 23, 80)
    assert not other.stop_after_equil and other.temperature == args.temperature
    for change in (["--pressure-GPa", "101"], ["--no-compensated"], ["--production-steps", "20"]):
        with pytest.raises(SystemExit):
            example.options(resume + change)
    for step in (23, 24):
        monkeypatch.setattr(pydyn.checkpoint, "read_checkpoint_frame", lambda _: SimpleNamespace(step=step))
        if step == 23:
            assert example.options(resume + ["--equil-steps", "33"]).equil_steps == 33
        else:
            with pytest.raises(SystemExit):
                example.options(resume + ["--equil-steps", "33"])
