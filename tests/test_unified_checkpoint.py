"""Public checkpoint continuation across independent processes."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("kind", ["nve", "fire"])
def test_unified_checkpoint_continues_in_fresh_process(tmp_path, kind):
    root = Path(__file__).resolve().parents[1]
    for leg in ("continuous", "prefix", "resume"):
        result = subprocess.run(
            [
                sys.executable, "-m", "tests.checkpoint_workers.stage1",
                kind, leg, str(tmp_path),
            ],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{kind}/{leg}\n{result.stdout}{result.stderr}"

    with (
        np.load(tmp_path / "continuous.npz", allow_pickle=False) as continuous,
        np.load(tmp_path / "prefix.npz", allow_pickle=False) as prefix,
        np.load(tmp_path / "resume.npz", allow_pickle=False) as resume,
    ):
        np.testing.assert_array_equal(continuous["step"], np.arange(1, 21))
        assert set(continuous.files) == set(prefix.files)
        for field in continuous.files:
            control = continuous[field]
            restored = resume[f"restored_{field}"]
            assert restored.dtype == control.dtype, field
            assert restored.shape == control.shape[1:], field
            assert restored.tobytes() == control[7].tobytes(), f"step 8 / {field}"
            joined = np.concatenate((prefix[field], resume[field]))
            assert joined.dtype == control.dtype, field
            assert joined.shape == control.shape, field
            for step, (actual, expected) in enumerate(zip(joined, control), 1):
                assert actual.tobytes() == expected.tobytes(), f"step {step} / {field}"
