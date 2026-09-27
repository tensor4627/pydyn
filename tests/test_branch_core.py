"""The core development branch must remain usable without sampling."""

import importlib.util


def test_sampling_package_is_absent_from_core_branch():
    assert importlib.util.find_spec("pydyn.sampling") is None


def test_dynamics_import_keeps_sampling_absent():
    import pydyn.dynamics  # noqa: F401
    assert importlib.util.find_spec("pydyn.sampling") is None
