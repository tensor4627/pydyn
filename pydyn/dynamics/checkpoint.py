"""Checkpoint adapter for a configured molecular dynamics trajectory."""
from copy import copy
from dataclasses import replace
import math
from types import MappingProxyType

from .._driver_checkpoint import config_value, require_match, typename
from ..checkpoint import _components, collect_component_state, restore_component_state
from ..forces.ownership import component_evaluators


def component_config(component):
    from .ensembles import (
        BerendsenTemperatureOp, MomentumOp, MTTKNPT, NVTBerendsen,
        NVTNoseHoover, OptimizedVelocityVerlet, PositionOp, SpinLLG, SpinMTTKNPT,
        SpinNVTNoseHoover, TSPINDriftOp, TSPINKickOp, TSPINNVE, TSPINNVT,
        VelocityVerlet,
    )
    from .ensembles.barostat import BarostatConfig
    from .ensembles.nhc import (
        MTTKNPTBarostatOp, NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp,
    )
    from .ensembles.npt import BoxMomentumOp, BoxOp, MomentumOp as NPTMomentumOp
    from .ensembles.npt import PositionOp as NPTPositionOp
    cls = type(component)
    if cls in (MomentumOp, PositionOp, VelocityVerlet, OptimizedVelocityVerlet,
               NVTBerendsen, NVTNoseHoover, MTTKNPT, SpinLLG,
               SpinMTTKNPT, SpinNVTNoseHoover, TSPINDriftOp, TSPINKickOp,
               TSPINNVE, TSPINNVT):
        return {}
    if cls in (BerendsenTemperatureOp, NoseHooverChainThermostatOp,
               TSPINNoseHooverChainThermostatOp):
        fields = ("t_tau",)
        if cls in (NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp):
            fields += ("tchain", "tloop")
        return {field: config_value(getattr(component, field)) for field in fields}
    if cls in (BoxMomentumOp, BoxOp, NPTMomentumOp, NPTPositionOp, MTTKNPTBarostatOp):
        config = component.config
        if type(config) is not BarostatConfig:
            raise TypeError(f"{typename(config)} is not a supported checkpoint barostat")
        settings = {"components": list(config.components), "couple": config.couple,
                    "component_taus": list(config.component_taus)}
        if cls is MTTKNPTBarostatOp:
            settings.update(pchain=component.pchain, ploop=component.ploop)
        return settings
    config = getattr(component, "checkpoint_config", None)
    if callable(config):
        if (not callable(getattr(component, "state_dict", None))
                and getattr(component, "checkpoint_stateless", False) is not True):
            raise TypeError(f"{typename(component)} must declare checkpoint_stateless or export state")
        return config()
    raise TypeError(f"{typename(component)} needs checkpoint_config and a state export for restart")


def _routes(sim):
    records = []
    indices, evaluators = {}, []
    for descriptor, component in _components(sim):
        kind = descriptor["slots"][0][0]
        if kind == "extension":
            continue
        routes = []
        describe = getattr(component, "checkpoint_evaluators", None)
        actual = component_evaluators(component) if describe is None else tuple(describe())
        for evaluator in actual:
            if id(evaluator) not in indices:
                indices[id(evaluator)] = len(evaluators)
                evaluators.append(evaluator)
            routes.append(indices[id(evaluator)])
        records.append({**descriptor, "parameters": component_config(component),
                        "evaluators": routes})
    return records, evaluators


def configuration(sim):
    from ..forces.checkpoint import evaluator_graph

    records, evaluators = _routes(sim)
    return {"dt": float(sim.dt), "components": records,
            "models": evaluator_graph(evaluators, sim.hooks),
            "operator_times": [float(ts) for _, ts in sim.ensemble.op_list],
            "context": config_value(sim.context), "trajectory_seed": None}


def _evaluator_state_methods(evaluator):
    save = getattr(evaluator, "state_dict", None)
    load = getattr(evaluator, "load_state_dict", None)
    if (save is not None or load is not None) and not (callable(save) and callable(load)):
        raise TypeError("Stateful evaluators need paired checkpoint methods")
    return save, load


def _resolved_targets(conditions, context):
    return {
        "target_temp": conditions.target_temp,
        "reference_target_temp": conditions.reference_target_temp,
        "target_stress": dict(conditions.target_stress),
        "target_stress_is_static": conditions.target_stress_is_static,
    }


def _restore_conditions(sim, clock, targets):
    from ..context import ResolvedSimulationContext

    step, time = clock
    current = sim.context.resolve(step=step, time=time)
    live_targets = _resolved_targets(current, sim.context)
    if targets == live_targets:
        return current
    # The caller may have changed targets since the last completed step.
    # Reconstruct the stage still bound to the piston until the next step.
    if type(current) is not ResolvedSimulationContext or set(targets) != set(live_targets):
        raise ValueError("Unsupported MD resolved conditions in checkpoint")
    stress = targets["target_stress"]
    flags = ("target_stress_is_static",)
    if (not isinstance(stress, dict)
            or any(type(value) not in (int, float) for value in stress.values())
            or any(type(targets[key]) is not bool for key in flags)
            or any(targets[key] is not None and type(targets[key]) not in (int, float)
                   for key in ("target_temp", "reference_target_temp"))):
        raise ValueError("Invalid MD resolved conditions in checkpoint")
    return replace(
        current, target_temp=targets["target_temp"],
        reference_target_temp=targets["reference_target_temp"],
        target_stress=MappingProxyType(stress.copy()),
        target_stress_is_static=targets["target_stress_is_static"],
    )


def collect(sim):
    components = collect_component_state(sim)
    for descriptor in components["layout"]:
        if descriptor["slots"][0][0] == "extension" and not descriptor["stateful"]:
            raise TypeError(f"Missing checkpoint state export for {descriptor['type']}")
    evaluator_payloads = []
    for evaluator in _routes(sim)[1]:
        save, _ = _evaluator_state_methods(evaluator)
        payload = None if save is None else save(sim.state, sim.conditions)
        if save is not None and not isinstance(payload, dict):
            raise TypeError("Evaluator state_dict must return a dictionary")
        evaluator_payloads.append(payload)
    return {"time": sim.time, "conditions_clock": sim._conditions_clock,
            "resolved_targets": _resolved_targets(sim.conditions, sim.context),
            "components": components, "evaluators": evaluator_payloads,
            "trajectory_noise_pending": False}


def _stage_layout(sim, core, saved, conditions):
    """Create built-in initialization templates without touching the live State."""
    from ..state import (
        CanonicalSpinExtension, MTTKBarostatExtension, NHThermostatExtension,
        SpinExtension, TSPINNHThermostatExtension,
    )
    from .ensembles.nhc import (
        MTTKNPTBarostatOp, NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp,
    )
    stage = copy(sim)
    stage.state = copy(sim.state)
    stage.state._extensions = sim.state._extensions.copy()
    vars(stage.state).update(core)
    def install_template(original, template):
        for name, ext in stage.state.iter_extensions():
            if ext is original:
                stage.state.register_extension(template, name=name)

    extension_ops = (MTTKNPTBarostatOp,
                     NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp)
    for op, _ in sim.ensemble.op_list:
        if type(op) in extension_ops:
            op.extend_state(stage.state, conditions)

    records = _components(stage)
    require_match(saved["layout"], [descriptor for descriptor, _ in records], "component layout")
    staged_extensions = (CanonicalSpinExtension, SpinExtension, MTTKBarostatExtension,
                         NHThermostatExtension, TSPINNHThermostatExtension)
    for (descriptor, ext), payload in zip(records, saved["payloads"]):
        if descriptor["slots"][0][0] == "extension" and type(ext) in staged_extensions:
            template = copy(ext)
            template.load_state_dict(payload, stage.state, conditions)
            install_template(ext, template)
    stage.ensemble.validate_state(stage.state)
    check_entry = getattr(stage.ensemble, "check_step_entry", None)
    if check_entry is not None:
        check_entry(stage.state, conditions)
    return {name: ext for name, ext in stage.state.iter_extensions()
            if not sim.state.has_extension(name)}


def restore(sim, step, core, progress, model_states=()):
    time = progress["time"]
    if type(time) not in (float, int) or not math.isfinite(time) or time < 0:
        raise ValueError("Invalid MD checkpoint time")
    saved = progress["components"]
    if saved["schema"] != "pydyn-components-v1":
        raise ValueError("Unsupported MD component checkpoint schema")
    if saved["clock"] != {"step": step, "dt": sim.dt, "time": time}:
        raise ValueError("Checkpoint MD/component clock mismatch")
    if (not isinstance(saved["layout"], list) or not isinstance(saved["payloads"], list)
            or len(saved["layout"]) != len(saved["payloads"])
            or progress["trajectory_noise_pending"] is not False):
        raise ValueError("Invalid MD checkpoint progress")
    for descriptor, payload in zip(saved["layout"], saved["payloads"]):
        if (descriptor["stateful"] and not isinstance(payload, dict)) or (
                not descriptor["stateful"] and payload is not None):
            raise ValueError("Invalid MD component checkpoint payload")
    clock = progress["conditions_clock"]
    if type(clock) is not tuple or len(clock) != 2:
        raise ValueError("Invalid MD thermodynamic conditions clock")
    conditions_step, conditions_time = clock
    if (type(conditions_step) is not int
            or conditions_step not in (step, max(0, step - 1))
            or type(conditions_time) not in (int, float)
            or not 0 <= conditions_time <= time
            or (conditions_step == step and conditions_time != time)):
        raise ValueError("Invalid MD thermodynamic conditions clock")
    conditions = _restore_conditions(sim, clock, progress["resolved_targets"])
    validate = getattr(sim.ensemble, "validate_resolved_targets", None)
    if validate is not None:
        validate(conditions)
    new_extensions = _stage_layout(sim, core, saved, conditions)
    evaluator_payloads = progress["evaluators"]
    evaluators = _routes(sim)[1]
    if not isinstance(evaluator_payloads, list) or len(evaluator_payloads) != len(evaluators):
        raise ValueError("Invalid MD evaluator checkpoint layout")
    loads = [_evaluator_state_methods(evaluator)[1] for evaluator in evaluators]
    for load, payload in zip(loads, evaluator_payloads):
        if (load is None and payload is not None) or (load is not None and not isinstance(payload, dict)):
            raise ValueError("Invalid MD evaluator checkpoint payload")

    try:
        vars(sim.state).update(core)
        for name, ext in new_extensions.items():
            sim.state.register_extension(ext, name=name)
        sim.step_count, sim.time = step, time
        sim.conditions = conditions
        sim._conditions_clock = clock
        sim._call_hooks("validate", sim)
        restore_component_state(sim, saved, model_states=model_states)
        sim.ensemble.validate_state(sim.state)
        check_entry = getattr(sim.ensemble, "check_step_entry", None)
        if check_entry is not None:
            check_entry(sim.state, sim.conditions)
        for load, payload in zip(loads, evaluator_payloads):
            if load is not None:
                load(payload, sim.state, sim.conditions)
        sim._call_hooks("on_initialize", sim)
        sim._initialized = True
    except BaseException as error:
        sim._hook_error(error)
        sim._failed = True
        raise
