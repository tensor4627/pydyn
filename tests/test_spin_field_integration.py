"""Real Torch field checks run outside shared Torch mocks."""

from pathlib import Path
import subprocess
import sys


def test_spin_fields_real_torch():
    root = Path(__file__).resolve().parents[1]
    suite = root / "tests/gpu_checks/spin_fields"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(suite), "--confcutdir=" + str(suite), "-q"],
        cwd=root, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
