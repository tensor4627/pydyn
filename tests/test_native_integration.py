"""Run real-Torch native CUDA regressions apart from the shared Torch mocks."""
from pathlib import Path
import subprocess
import sys


def test_native_real_torch_suite():
    root = Path(__file__).resolve().parents[1]
    suite = root / "tests/gpu_checks/native"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(suite), "--confcutdir=" + str(suite), "-vv", "-x", "--tb=short"],
        cwd=root, capture_output=True, text=True, timeout=3600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
