"""Compare the first continued step with a force provider carrying trajectory state."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("kind", ["verlet", "composite", "fire", "mc"])
def test_initial_frame_restraint_survives_restart(tmp_path, kind):
    root = Path(__file__).resolve().parents[1]
    for leg in ("control", "prefix", "resume"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.checkpoint_workers.physical_state", kind, leg, str(tmp_path)],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{kind}/{leg}\n{result.stdout}{result.stderr}"

    with np.load(tmp_path / "control.npz") as control, np.load(tmp_path / "resume.npz") as resumed:
        for key in control:
            np.testing.assert_array_equal(resumed[key], control[key], err_msg=key)
