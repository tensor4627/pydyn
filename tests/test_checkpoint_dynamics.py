"""Restart the public MD algorithms in independent processes."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


CASES = (
    "optimized", "berendsen", "nhc", "npt_ramp", "npt_pressure_edit", "llg", "spin_nvt",
    "spin_npt", "tspin_nve", "tspin_nvt",
)


@pytest.mark.parametrize("kind", CASES)
def test_md_checkpoint_continues_in_fresh_process(tmp_path, kind):
    root = Path(__file__).resolve().parents[1]
    for leg in ("continuous", "prefix", "resume"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.checkpoint_workers.dynamics", kind, leg, str(tmp_path)],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{kind}/{leg}\n{result.stdout}{result.stderr}"

    with (
        np.load(tmp_path / "continuous.npz", allow_pickle=False) as control,
        np.load(tmp_path / "prefix.npz", allow_pickle=False) as prefix,
        np.load(tmp_path / "resume.npz", allow_pickle=False) as resume,
    ):
        count = len(prefix["step"])
        assert set(control.files) == set(prefix.files)
        np.testing.assert_array_equal(control["step"], np.arange(1, 8))
        for field in control.files:
            expected = control[field]
            restored = resume[f"restored_{field}"]
            assert restored.dtype == expected.dtype, field
            assert restored.shape == expected.shape[1:], field
            assert restored.tobytes() == expected[count - 1].tobytes(), f"restored {field}"
            joined = np.concatenate((prefix[field], resume[field]))
            assert joined.dtype == expected.dtype, field
            assert joined.shape == expected.shape, field
            for step, (actual, reference) in enumerate(zip(joined, expected), 1):
                assert actual.tobytes() == reference.tobytes(), f"step {step}, {field}"
