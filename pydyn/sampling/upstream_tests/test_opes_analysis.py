from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pydyn.sampling.base.opes_analysis import (
    KB_EV_PER_K,
    OPESLog,
    analyze_opes_flooding,
    read_opes_log,
    reweight_opes_fes,
    save_opes_fes,
    write_json,
)


def test_headered_log_and_total_bias_reweighting(tmp_path: Path):
    path = tmp_path / "OPES_COLVAR"
    path.write_text(
        "#! FIELDS step bias cv_0 extra_bias status\n"
        "#! SET cv_size 1\n"
        "0 0.0 -3.0 0.0 0\n"
        "1 0.1 3.1 0.05 1\n",
        encoding="utf-8",
    )
    log = read_opes_log(path)
    assert log.fields == ("step", "bias", "cv_0", "extra_bias", "status")
    assert log.metadata["cv_size"] == "1"
    result = reweight_opes_fes(
        log,
        cv_columns=["cv_0"],
        temperature=300.0,
        bins=[8],
        lower=[-math.pi],
        upper=[math.pi],
        periodic=[True],
        extra_bias_columns=["extra_bias"],
        blocks=2,
    )
    expected_delta = 0.15 / (KB_EV_PER_K * 300.0)
    assert result.log_weights.tolist() == pytest.approx([-expected_delta, 0.0])
    assert result.effective_sample_size > 1.0
    assert result.finite_bins >= 1


def test_rct_is_never_implicitly_used_for_reweighting():
    fields = ("step", "bias", "rct", "cv_0")
    data = np.asarray([[0.0, 0.0, -100.0, 0.0], [1.0, 0.0, 100.0, 1.0]])
    result = reweight_opes_fes(
        OPESLog(fields, data, {}),
        cv_columns=["cv_0"],
        temperature=300.0,
        bins=[2],
        lower=[0.0],
        upper=[2.0],
        blocks=1,
    )
    assert result.log_weights.tolist() == [0.0, 0.0]
    assert result.probability.tolist() == pytest.approx([0.5, 0.5])


def test_flooding_stops_acceleration_integral_at_first_target():
    fields = ("step", "bias", "status")
    data = np.asarray([[0.0, 0.0, -1.0], [1.0, 0.02, 0.0], [2.0, 0.04, 1.0], [3.0, 9.0, 1.0]])
    result = analyze_opes_flooding(
        OPESLog(fields, data, {}), temperature=300.0, time_step=0.5
    )
    expected = np.exp(data[:3, 1] / (KB_EV_PER_K * 300.0))
    assert result.reached_target
    assert result.first_passage_step == 2
    expected_time = np.asarray([0.0, 0.5, 1.0])
    expected_unbiased = float(np.trapezoid(expected, x=expected_time))
    assert result.biased_time == pytest.approx(1.0)
    assert result.unbiased_time == pytest.approx(expected_unbiased)
    assert result.acceleration_factor == pytest.approx(expected_unbiased)


def test_flooding_uses_actual_irregular_step_axis():
    fields = ("step", "bias", "status")
    data = np.asarray([[10.0, 0.0, -1.0], [12.0, 0.01, 0.0], [17.0, 0.03, 1.0]])
    result = analyze_opes_flooding(
        OPESLog(fields, data, {}), temperature=300.0, time_step=0.25
    )
    factors = np.exp(data[:, 1] / (KB_EV_PER_K * 300.0))
    times = np.asarray([0.0, 0.5, 1.75])
    expected_unbiased = float(np.trapezoid(factors, x=times))
    assert result.biased_time == pytest.approx(1.75)
    assert result.unbiased_time == pytest.approx(expected_unbiased)
    assert result.acceleration_factor == pytest.approx(expected_unbiased / 1.75)


def test_flooding_rejects_duplicate_or_reversed_steps():
    fields = ("step", "bias", "status")
    data = np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_opes_flooding(
            OPESLog(fields, data, {}), temperature=300.0, time_step=0.5
        )


def test_headerless_log_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.log"
    path.write_text("0 1 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="headered OPES log"):
        read_opes_log(path)


def test_analysis_writers_create_output_directories(tmp_path: Path):
    fields = ("step", "bias", "cv_0")
    data = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.01, 1.0]])
    result = reweight_opes_fes(
        OPESLog(fields, data, {}),
        cv_columns=["cv_0"],
        temperature=300.0,
        bins=[2],
        lower=[0.0],
        upper=[2.0],
        blocks=1,
    )
    output = tmp_path / "nested" / "fes"
    save_opes_fes(
        result,
        text_path=output / "fes.txt",
        npz_path=output / "fes.npz",
        png_path=output / "fes.png",
    )
    write_json(tmp_path / "nested" / "summary" / "summary.json", {"ok": True})
    assert (output / "fes.txt").is_file()
    assert (output / "fes.npz").is_file()
    assert (output / "fes.png").is_file()
    assert (tmp_path / "nested" / "summary" / "summary.json").is_file()
