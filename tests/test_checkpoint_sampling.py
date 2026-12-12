"""Independent-process acceptance for MC and complete bias checkpoints."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("kind", ["mc", "embedded", "metad"])
def test_sampling_checkpoint_continues_in_fresh_process(tmp_path, kind):
    if kind == "metad":
        pytest.importorskip("pygas")
    root = Path(__file__).resolve().parents[1]
    legs = ["continuous", "prefix", "resume"]
    if kind == "metad":
        legs.append("dedicated")
    for leg in legs:
        result = subprocess.run(
            [
                sys.executable, "-m", "tests.checkpoint_workers.sampling",
                kind, leg, str(tmp_path),
            ],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{kind}/{leg}\n{result.stdout}{result.stderr}"

    with (
        np.load(tmp_path / "continuous.npz", allow_pickle=False) as control,
        np.load(tmp_path / "prefix.npz", allow_pickle=False) as prefix,
        np.load(tmp_path / "resume.npz", allow_pickle=False) as resume,
    ):
        for key in control.files:
            np.testing.assert_array_equal(
                np.concatenate((prefix[key], resume[key])), control[key], err_msg=key,
            )
        if kind in ("mc", "embedded"):
            assert 0 < control["decision"].sum() < len(control["decision"])
            assert resume["attempted"][-1] == len(control["decision"])
        if kind.startswith("metad"):
            assert resume["step"][0] == 5
            np.testing.assert_array_equal(resume["deposits"], [2, 3, 3, 4])
        if kind == "metad":
            with np.load(tmp_path / "dedicated.npz", allow_pickle=False) as dedicated:
                for key in resume.files:
                    np.testing.assert_array_equal(dedicated[key], resume[key], err_msg=key)

    if kind.startswith("metad"):
        for name in ("GASCVsteps.txt", "GASCVlog.txt", "GASGaussian.txt"):
            _assert_segment_rows(
                tmp_path / "continuous-sampling" / name,
                tmp_path / "prefix-sampling" / name,
                tmp_path / "resume-sampling" / name,
            )


def _assert_segment_rows(continuous, prefix, resumed):
    def read_rows(path):
        return [line for line in path.read_text().splitlines() if not line.startswith("#!")]

    assert read_rows(prefix) + read_rows(resumed) == read_rows(continuous)
