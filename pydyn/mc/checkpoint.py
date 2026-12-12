"""Continuation of a configured standalone Monte Carlo run."""

from .._driver_checkpoint import config_value, extension_slots, typename
from ..forces.checkpoint import evaluator_identity
from .energy import ForceEvaluatorEnergy
from .moves import CartesianSpinMove, SpinRotationMove
from .random import AttemptRandomStream
from .sampler import MetropolisSampler
from .targets import CanonicalTarget


def sampler_configuration(sampler, *, include_evaluator):
    """Describe the built-in sampler controls separately from attempt progress."""
    if type(sampler) is not MetropolisSampler:
        raise TypeError(f"Unsupported checkpoint sampler {typename(sampler)}")
    if type(sampler.energy) is not ForceEvaluatorEnergy:
        raise TypeError(f"Unsupported checkpoint MC energy {typename(sampler.energy)}")
    if type(sampler.target) is not CanonicalTarget:
        raise TypeError(f"Unsupported checkpoint MC target {typename(sampler.target)}")
    if type(sampler.random_stream) is not AttemptRandomStream:
        raise TypeError(f"Unsupported checkpoint MC random stream {typename(sampler.random_stream)}")
    for move in sampler.schedule.moves:
        if type(move) not in (CartesianSpinMove, SpinRotationMove):
            raise TypeError(f"Unsupported checkpoint MC move {typename(move)}")
    config = {
        "schedule": sampler.schedule.state_dict(),
        "move_types": [typename(move) for move in sampler.schedule.moves],
        "target": typename(sampler.target),
        "stream": typename(sampler.random_stream),
        "energy_properties": list(sampler.energy.properties),
    }
    if include_evaluator:
        config["model"] = evaluator_identity(sampler.energy.force_evaluator)
    return config


def _sweep_size(driver):
    if driver.attempts_per_sweep is not None:
        return driver.attempts_per_sweep
    return driver.sampler.default_attempts(driver.state)


def configuration(driver):
    return {
        "context": config_value(driver.context),
        "attempts_per_sweep": _sweep_size(driver),
        "sampler": sampler_configuration(driver.sampler, include_evaluator=True),
        "extensions": [[typename(ext), names] for ext, names in extension_slots(driver.state)],
    }


def collect(driver):
    sampler = driver.sampler
    saved_sampler = sampler.state_dict()
    sampler._verify_current_energy(
        driver.state, driver.conditions, saved_sampler["current_energy"],
        mismatch="MC checkpoint energy differs from State; call sampler.synchronize "
                 "after external State changes",
    )
    return {
        "sampler": saved_sampler,
        "last_changed_fields": None if driver.sampler.last_changed_fields is None
        else sorted(driver.sampler.last_changed_fields),
        "extensions": [ext.state_dict(driver.state, driver.conditions)
                       for ext, _ in extension_slots(driver.state)],
    }


def restore(driver, step, core, progress, model_states=()):
    attempts = _sweep_size(driver)
    extensions = extension_slots(driver.state)
    saved_extensions = progress["extensions"]
    if not isinstance(saved_extensions, list) or len(saved_extensions) != len(extensions):
        raise ValueError("MC checkpoint State extension slots differ")
    changed_fields = progress["last_changed_fields"]
    if changed_fields is not None and (
        not isinstance(changed_fields, list) or any(type(name) is not str for name in changed_fields)
    ):
        raise ValueError("Invalid checkpoint MC changed fields")
    # Standalone sweeps resolve the context at their pre-sweep index and time zero.
    conditions = driver.context.resolve(step=max(step - 1, 0), time=0.0)
    try:
        vars(driver.state).update(core)
        for (ext, _), payload in zip(extensions, saved_extensions):
            ext.load_state_dict(payload, driver.state, conditions)
        for model, payload in model_states:
            model.load_state_dict(payload, driver.state, conditions)
        driver.sampler.load_state_dict(progress["sampler"], driver.state, conditions)
    except BaseException:
        driver._failed = True
        raise
    driver.sampler.last_changed_fields = None if changed_fields is None else frozenset(changed_fields)
    driver.step_count, driver.attempts_per_sweep = step, attempts
    driver.conditions = conditions
    driver._initialized = True
