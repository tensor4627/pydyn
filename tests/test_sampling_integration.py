"""Keep real Torch tests isolated from this suite's shared Torch mocks."""
from pathlib import Path
import subprocess
import sys


def test_sampling_real_torch_suite():
    root = Path(__file__).resolve().parents[1]
    suite = root / "tests/gpu_checks/sampling"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(suite), "--confcutdir=" + str(suite), "-q"],
        cwd=root, capture_output=True, text=True, timeout=3600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
