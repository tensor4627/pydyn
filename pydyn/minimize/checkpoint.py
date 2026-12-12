"""FIRE continuation on the configured generalized-coordinate layout."""
import math

import cupy as cp
import numpy as np

from .._driver_checkpoint import config_value, extension_slots, typename
from .filters import AtomDOF, CellDOF, CompositeDOF, SpinDOF
from .fire import FIRE


def _dof(adapter):
    result = {"type": typename(adapter), "size": adapter.n_dof()}
    if type(adapter) is CompositeDOF:
        result["children"] = [_dof(child) for child in adapter.adapters]
    elif type(adapter) is SpinDOF:
        result["mu"] = adapter.mu
    elif type(adapter) not in (AtomDOF, CellDOF):
        raise TypeError(f"Unsupported optimization DOF {typename(adapter)}")
    return result


def configuration(driver):
    from ..forces.checkpoint import evaluator_identity

    opt = driver.optimizer
    if type(opt) is not FIRE:
        raise TypeError(f"Missing checkpoint state export for optimizer {typename(opt)}")
    return {"dof": _dof(driver.adapter), "optimizer": typename(opt),
            "extensions": [[typename(ext), names] for ext, names in extension_slots(driver.state)],
            "parameters": {key: getattr(opt, key) for key in
                           ("dt_start", "dt_max", "N_min", "f_inc", "f_dec", "alpha_start", "f_alpha")},
            "context": config_value(driver.context), "model": evaluator_identity(driver.force_evaluator)}


def collect(driver):
    opt = driver.optimizer
    extensions = [ext.state_dict(driver.state, driver.context) for ext, _ in extension_slots(driver.state)]
    return {"velocity": opt._v, "dt": opt.dt, "alpha": opt.alpha, "positive": opt._N_pos,
            "forces": driver.current_forces, "converged": driver.converged, "extensions": extensions}


def restore(driver, step, core, progress, model_states=()):
    size = driver.adapter.n_dof()
    def vector(key):
        data = progress[key]
        if data is None and step == 0:
            return None
        if not isinstance(data, np.ndarray) or data.shape != (size,) or not np.isfinite(data).all():
            raise ValueError(f"Invalid FIRE {key} for configured DOF")
        return cp.asarray(data)

    velocity, forces = vector("velocity"), vector("forces")
    dt, alpha, positive = progress["dt"], progress["alpha"], progress["positive"]
    if (not math.isfinite(dt) or dt <= 0 or not math.isfinite(alpha)
            or type(positive) is not int or positive < 0):
        raise ValueError("Invalid FIRE optimizer history")
    extensions = extension_slots(driver.state)
    if len(extensions) != len(progress["extensions"]):
        raise ValueError("FIRE checkpoint extension layout mismatch")
    try:
        vars(driver.state).update(core)
        for (ext, _), data in zip(extensions, progress["extensions"]):
            ext.load_state_dict(data, driver.state, driver.context)
        for model, payload in model_states:
            model.load_state_dict(payload, driver.state, driver.context)
        driver.force_evaluator.invalidate()
    except BaseException:
        driver._failed = True
        raise
    opt = driver.optimizer
    opt._v, opt.dt, opt.alpha, opt._N_pos = velocity, dt, alpha, positive
    driver.current_forces = forces
    driver.step_count, driver.converged = step, progress["converged"]
