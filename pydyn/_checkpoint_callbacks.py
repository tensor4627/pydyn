"""Describe restartable scientific callbacks independently of observer output."""
import sys
from types import FunctionType

from .checkpoint import copy_payload
from .observers import (
    CallbackObserver, CheckpointWriter, ConsoleLogger, HistoryRecorder, Observer,
    StateValidator, TableLogger, TrajectoryWriter, scheduled_interval,
)


_MONITOR_TYPES = (
    Observer, CheckpointWriter, ConsoleLogger, HistoryRecorder,
    StateValidator, TableLogger, TrajectoryWriter,
)
_OPTIONAL_MONITORS = {
    "pydyn.bias.colvar_log": "ColvarLogger",
    "pydyn.bias.integrations.pydyn_checkpoint": "PairedCheckpointWriter",
}


def _plain_monitor(component):
    cls = type(component)
    name = _OPTIONAL_MONITORS.get(cls.__module__)
    if name is not None and cls is getattr(sys.modules.get(cls.__module__), name, None):
        return True
    return cls in _MONITOR_TYPES or cls is FunctionType


def relative_callback_layout(layout):
    """Compare scientific registrations in order, ignoring output-only slots.

    Version 1 files record positions in the complete observer list. Preserve
    those positions on disk and remove gaps only while checking a restart.
    """
    positions = [position for owner in layout for position, _ in owner["slots"]]
    if (any(type(position) is not int or position < 0 for position in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("Invalid checkpoint callback slot positions")
    rank = {position: index for index, position in enumerate(sorted(positions))}
    return [
        {**owner, "slots": [[rank[pos], interval] for pos, interval in owner["slots"]]}
        for owner in layout
    ]


def callbacks(driver):
    """Return ordered layout and one owner per stateful scientific callback.

    Ordinary Python functions may monitor or perform stateless updates. They
    must not hide restart state in closures, function attributes or globals.
    Output observer files and histories belong to the output lifecycle.
    """
    layout, components, indices = [], [], {}
    for index, observer in enumerate(driver.observers):
        cadence = scheduled_interval(observer)
        wrapped = type(observer) is CallbackObserver and cadence is not None
        component = observer.callback if wrapped else observer
        cls = type(component)
        name = f"{cls.__module__}.{cls.__qualname__}"
        save = getattr(component, "state_dict", None)
        load = getattr(component, "load_state_dict", None)
        if save is None and load is None:
            if _plain_monitor(component) or getattr(component, "checkpoint_stateless", False) is True:
                continue
            raise TypeError(
                f"Checkpoint observer {name} at slot {index} requires state_dict/load_state_dict "
                "or checkpoint_stateless=True"
            )
        if not (callable(save) and callable(load)):
            raise TypeError(
                f"Checkpoint observer {name} at slot {index} must expose both "
                "state_dict and load_state_dict"
            )
        if not wrapped and isinstance(observer, Observer):
            cadence = int(observer.interval)
        slot = [index, cadence]
        if id(component) in indices:
            layout[indices[id(component)]]["slots"].append(slot)
            continue
        describe = getattr(component, "checkpoint_config", None)
        if describe is not None and not callable(describe):
            raise TypeError(f"Checkpoint observer {name} checkpoint_config must be callable")
        config = None if describe is None else copy_payload(describe())
        indices[id(component)] = len(components)
        layout.append({"type": name, "slots": [slot], "configuration": config})
        components.append(component)
    return layout, components
