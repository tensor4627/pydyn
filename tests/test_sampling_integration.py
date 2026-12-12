"""Keep real Torch tests isolated from this suite's shared Torch mocks."""
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(find_spec("pygas") is None, reason="External pyGAS is not installed")
def test_sampling_real_torch_suite():
    root = Path(__file__).resolve().parents[1]
    suite = root / "tests/gpu_checks/sampling"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(suite), "--confcutdir=" + str(suite), "-q"],
        cwd=root, capture_output=True, text=True, timeout=3600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
