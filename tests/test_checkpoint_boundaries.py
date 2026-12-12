"""Driver publication boundaries, including periodic saving and failed writes."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("kind,registration", [
    ("fire", "list"), ("nve", "list"), ("fire", "before"), ("nve", "attach"),
])
def test_resumed_outputs_preserve_original_files(tmp_path, kind, registration):
    from tests.checkpoint_workers.boundaries import samples

    root = Path(__file__).resolve().parents[1]
    worker = [sys.executable, "-m", "tests.checkpoint_workers.output_segments", kind]
    subprocess.run([*worker, "prefix", str(tmp_path)], check=True, cwd=root, timeout=180)
    assert samples(tmp_path, "") == [1, 2, 3]
    outputs = (tmp_path / "md.tsv", tmp_path / "atoms.xyz")
    original_files = {path: path.read_bytes() for path in outputs}

    subprocess.run([*worker, registration, str(tmp_path)], check=True, cwd=root, timeout=180)
    for path, original in original_files.items():
        assert path.read_bytes() == original, path.name
    assert samples(tmp_path, ".part001") == [4, 5, 6]
    segments = sorted(path.name for path in tmp_path.glob("*.part*"))
    assert segments == ["atoms.part001.xyz", "md.part001.tsv"]


def test_earlier_checkpoint_survives_interrupted_write_and_resumes_in_new_segment(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for leg in ("first", "restart"):
        subprocess.run([sys.executable, "-m", "tests.checkpoint_workers.boundaries", str(tmp_path), leg],
                       check=True, cwd=root, timeout=180)


def test_periodic_fire_saves_after_convergence(tmp_path):
    from tests.checkpoint_workers.stage1 import make_driver
    driver = make_driver("fire", [])
    latest = tmp_path / "latest.npz"
    driver.checkpoint_every(1, latest)
    # Locate a convergence threshold between two successive force maxima.
    before = float(abs(driver.evaluator.evaluate()).max())
    driver.step()
    after = float(abs(driver.current_forces).max())
    assert after < before
    driver = make_driver("fire", [])
    driver.checkpoint_every(1, latest)
    assert driver.run(3, fmax=(before + after) / 2) == 1
    restored = make_driver("fire", [])
    restored.restore_checkpoint(latest)
    assert restored.converged
    assert restored.run(3, fmax=(before + after) / 2) == 1


def test_restart_matches_scientific_callbacks_across_output_changes(tmp_path):
    from pydyn.observers import HistoryRecorder
    from tests.checkpoint_workers.boundaries import MomentumAdjustment
    from tests.checkpoint_workers.stage1 import make_driver

    def build(registrations, *, record=False):
        sim = make_driver("nve", [])
        first, second = MomentumAdjustment(), MomentumAdjustment()
        if record:
            sim.observers.append(HistoryRecorder({}))
        for name, interval in registrations:
            sim.attach(first if name == "first" else second, interval=interval)
        return sim, first, second

    slots = [("first", 2), ("second", 1), ("first", 4)]
    original, _, _ = build(slots, record=True)
    original.run(2)
    checkpoint = original.save_checkpoint(tmp_path / "md.npz")
    original.finalize()

    restored, first, second = build(slots)
    restored.restore_checkpoint(checkpoint)
    assert (first.calls, second.calls, first.loads, second.loads) == (1, 2, 1, 1)
    restored.run(2)
    assert (first.calls, second.calls) == (3, 4)
    restored.finalize()

    for edited in (
        [slots[0], slots[2], slots[1]],               # reordered
        [slots[0], slots[1], ("second", 4)],          # different shared callback
        [slots[0], slots[1], ("first", 8)],           # changed cadence
    ):
        other, _, _ = build(edited)
        with pytest.raises(ValueError, match="callbacks"):
            other.restore_checkpoint(checkpoint)


def test_fire_restores_observer_before_step_and_run(tmp_path):
    from pydyn.observers import Observer, TableLogger
    from tests.checkpoint_workers.stage1 import make_driver

    class ForceHistory(Observer):
        def initialize(self):
            if not self.initialized:
                self.samples = []
            super().initialize()

        def observe(self, driver):
            self.samples.append(float(abs(driver.current_forces).max()))

        def state_dict(self, state, conditions):
            return {"samples": self.samples}

        def load_state_dict(self, payload, state, conditions):
            self.samples[:] = payload["samples"]

    def build():
        driver = make_driver("fire", [])
        history = ForceHistory()
        driver.observers.extend([history, TableLogger(tmp_path / "fire.tsv", {}, include_time=False)])
        return driver, history

    original, reference = build()
    original.checkpoint_every(2, tmp_path / "fire.npz")
    original.run(3, fmax=0.001)
    restored, history = build()
    restored.restore_checkpoint(tmp_path / "fire.npz")
    assert history.samples == reference.samples[:2]
    restored.step()
    assert history.samples == reference.samples
    restored.run(1, fmax=0.001)
    assert len(history.samples) == 4
    assert history.samples[:3] == reference.samples
    assert (tmp_path / "fire.part001.tsv").read_text().splitlines() == ["Step", "3", "4"]
