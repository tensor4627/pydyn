"""Observer classes for simulation and minimization monitoring."""

import sys
import weakref
from datetime import datetime
from pathlib import Path
from numbers import Integral

import cupy as cp
from ase.io import write


def initialize_observers(observers, segments=None):
    """Initialize observers that provide an initialize() hook."""
    for obs in observers:
        if segments is not None and segments.initialize_writer(obs) is obs:
            continue
        initialize = getattr(obs, "initialize", None)
        if initialize is not None:
            initialize()


def notify_observer(observer, driver):
    """Prepare a late-registered output before its first resumed callback."""
    segments = getattr(driver, "_output_segments", None)
    if segments is not None:
        segments.initialize_writer(observer)
    observer(driver)


def notify_observers(observers, driver):
    """Notify all observer callables with a simulation-like driver."""
    for obs in observers:
        notify_observer(obs, driver)


def finalize_observers(observers, segments=None):
    """Finalize observers that provide a finalize() hook."""
    for obs in observers:
        if segments is not None and segments.finalize_writer(obs) is obs:
            continue
        finalize = getattr(obs, "finalize", None)
        if finalize is not None:
            finalize()


class Observer:
    """Base observer for monitoring driver progress."""

    def __init__(self, interval=1):
        if isinstance(interval, bool) or not isinstance(interval, Integral):
            raise TypeError("interval must be a positive integer")
        if interval <= 0:
            raise ValueError("interval must be a positive integer")
        self.interval = int(interval)
        self.initialized = False

    def __call__(self, sim):
        if sim.step_count % self.interval != 0:
            return
        self.observe(sim)

    def initialize(self):
        """Initialize observer resources."""
        self.initialized = True

    def observe(self, sim):
        """Observe simulation or minimization state at the current step."""
        pass

    def finalize(self):
        """Clean up observer resources."""
        pass


class CallbackObserver(Observer):
    """Call ``callback(sim)`` after every ``interval`` completed steps.

    Register plain Python functions with ``Simulation.attach``. The explicit
    interval lets either execution backend schedule the next Python boundary.
    Return values are ignored; resources captured by the function remain the
    caller's responsibility.
    """

    def __init__(self, callback, interval=1):
        super().__init__(interval)
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback

    def observe(self, sim):
        self.callback(sim)


def _ensure_parent(filename):
    path = Path(filename)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


def reserve_segment(path, *, directory=False):
    """Exclusively reserve a sibling output name, including after a rollback."""
    base = Path(path)
    if directory and not base.name:
        base = base.resolve()
    base.parent.mkdir(parents=True, exist_ok=True)
    suffix = "" if directory else base.suffix
    stem = base.name if directory else base.stem
    index = 1
    while True:
        candidate = base.with_name(f"{stem}.part{index:03d}{suffix}")
        try:
            if directory:
                candidate.mkdir()
            else:
                candidate.touch(exist_ok=False)
            return candidate
        except FileExistsError:
            index += 1


class _RestoredOutputSegments:
    """Keep each output on one segment throughout a resumed trajectory."""

    def __init__(self):
        self._writers = {}
        # FIRE closes observers after each run and can reopen the same segment.
        self._active = set()

    def start(self, observer):
        writer = observer.callback if isinstance(observer, CallbackObserver) else observer
        key = id(writer)
        if key not in self._writers:
            start = getattr(writer, "start_output_segment", None)
            if start is None:
                return None
            start()
            # Removing a writer from driver.observers should release its resources.
            def forget(_):
                del self._writers[key]
                self._active.discard(key)

            try:
                self._writers[key] = weakref.ref(writer, forget)
            except TypeError:
                # Some user-defined callables with __slots__ cannot be weakly referenced.
                self._writers[key] = writer
        return writer

    def initialize_writer(self, observer):
        writer = self.start(observer)
        if writer is not None and id(writer) not in self._active:
            initialize_observers((writer,))
            self._active.add(id(writer))
        return writer

    def finalize_writer(self, observer):
        writer = observer.callback if isinstance(observer, CallbackObserver) else observer
        key = id(writer)
        if key in self._active:
            finalize_observers((writer,))
            self._active.remove(key)
        return writer if key in self._writers else None


def _as_scalar(value):
    if value is None:
        return float("nan")
    if isinstance(value, cp.ndarray):
        if value.size != 1:
            raise TypeError("Observer quantities must be scalar values")
        return float(value.reshape(-1)[0])
    if hasattr(value, "shape") and getattr(value, "shape") != ():
        if getattr(value, "size", None) != 1:
            raise TypeError("Observer quantities must be scalar values")
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _format_scalar(value):
    return "nan" if value != value else f"{value:.6e}"


def _quantity_row(quantities, driver):
    return {name: _as_scalar(func(driver)) for name, func in quantities.items()}


class TableLogger(Observer):
    """Write scalar quantities to a tab-separated text file."""

    def __init__(self, filename, quantities, interval=1, include_time=True):
        super().__init__(interval)
        self.filename = filename
        self.quantities = quantities
        self.include_time = include_time
        self.file = None
        self._segment_started = False

    def start_output_segment(self):
        self.filename = reserve_segment(self.filename)
        self._segment_started = True

    def initialize(self):
        """Open the log file and write the header."""
        super().initialize()
        try:
            _ensure_parent(self.filename)
            self.file = open(self.filename, "a" if self._segment_started else "w")
            if self._segment_started and self.file.tell():
                return
            columns = ["Step", *self.quantities.keys()]
            if self.include_time:
                columns.insert(0, "Time")
            self.file.write("\t".join(columns) + "\n")
        except IOError as e:
            raise IOError(f"Failed to open log file {self.filename}: {e}")

    def observe(self, sim):
        """Write current scalar values to the log file."""
        if self.file is None:
            return
        try:
            row = _quantity_row(self.quantities, sim)
            values = [str(sim.step_count), *(_format_scalar(v) for v in row.values())]
            if self.include_time:
                values.insert(0, datetime.now().strftime("%H:%M:%S"))
            self.file.write("\t".join(values) + "\n")
            self.file.flush()
        except IOError as e:
            raise IOError(f"Failed to write to log file: {e}")

    def finalize(self):
        """Close the log file safely."""
        if self.file is not None:
            try:
                self.file.close()
            except IOError:
                pass
            finally:
                self.file = None

    def __del__(self):
        """Ensure the file is closed on object destruction."""
        self.finalize()


class ConsoleLogger(Observer):
    """Print scalar quantities to stdout or another text stream."""

    def __init__(self, quantities, interval=1, stream=None, include_header=True):
        super().__init__(interval)
        self.quantities = quantities
        self.stream = stream
        self.include_header = include_header
        self._header_written = False

    def observe(self, sim):
        stream = self.stream if self.stream is not None else sys.stdout
        if self.include_header and not self._header_written:
            stream.write("\t".join(["Step", *self.quantities.keys()]) + "\n")
            self._header_written = True
        row = _quantity_row(self.quantities, sim)
        values = [str(sim.step_count), *(_format_scalar(v) for v in row.values())]
        stream.write("\t".join(values) + "\n")
        flush = getattr(stream, "flush", None)
        if flush is not None:
            flush()


class HistoryRecorder(Observer):
    """Record scalar quantities in memory for tests and short diagnostics."""

    def __init__(self, quantities, interval=1, include_step=True):
        super().__init__(interval)
        self.quantities = quantities
        self.include_step = include_step
        self.records = []

    def observe(self, sim):
        row = _quantity_row(self.quantities, sim)
        if self.include_step:
            row = {"Step": sim.step_count, **row}
        self.records.append(row)

    @property
    def latest(self):
        return self.records[-1] if self.records else None


def _resolve_path(obj, path):
    value = obj
    for part in path.split("."):
        value = getattr(value, part)
    return value


class StateValidator(Observer):
    """Raise when selected state arrays contain NaN or Inf values."""

    def __init__(self, fields=("r", "p", "box"), interval=1):
        super().__init__(interval)
        self.fields = tuple(fields)

    def observe(self, sim):
        for field in self.fields:
            value = _resolve_path(sim.state, field)
            if value is None:
                continue
            array = cp.asarray(value)
            if not bool(cp.all(cp.isfinite(array))):
                raise FloatingPointError(
                    f"Non-finite values detected in state.{field} "
                    f"at step {sim.step_count}"
                )


class TrajectoryWriter(Observer):
    """Write atomic configurations to an ASE-supported trajectory file."""

    def __init__(self, filename, interval=10, file_format="extxyz", append=False):
        super().__init__(interval)
        self.filename = filename
        self.file_format = file_format
        self.append = append
        self._has_written = False

    def start_output_segment(self):
        self.filename = reserve_segment(self.filename)
        self.append = self._has_written = False

    def observe(self, sim):
        atoms = sim.state.to_atoms()
        atoms.info["step"] = sim.step_count
        if hasattr(sim, "time"):
            atoms.info["time_ps"] = sim.time
        _ensure_parent(self.filename)
        append = self.append or self._has_written
        write(self.filename, atoms, format=self.file_format, append=append)
        self._has_written = True


class CheckpointWriter(Observer):
    """Write an atomic frame; opt in to a matched component-state companion."""

    def __init__(self, filename, interval=100, file_format="extxyz", *, components=False):
        super().__init__(interval)
        if type(components) is not bool:
            raise TypeError("components must be bool")
        self.filename = filename
        self.file_format = file_format
        self.components = components

    def observe(self, sim):
        if self.components:
            from .checkpoint import save_component_checkpoint
            save_component_checkpoint(sim, self.filename, file_format=self.file_format)
            return
        atoms = sim.state.to_atoms()
        _ensure_parent(self.filename)
        write(self.filename, atoms, format=self.file_format, append=False)


# Original implementations eligible for native execution.
_RESIDENT_INTERVAL_CALL = Observer.__call__

_CALLBACK_OBSERVE = CallbackObserver.observe


def scheduled_interval(observer):
    """Return a verified interval, or None for opaque per-step observers.

    The function inside CallbackObserver is still an opaque Python boundary.
    Only its schedule is known; its effects must be checked after invocation.
    """
    known = (CallbackObserver, TableLogger, ConsoleLogger, HistoryRecorder,
             StateValidator, TrajectoryWriter, CheckpointWriter)
    call = getattr(observer, '__call__', None)
    if (type(observer) not in known or '__call__' in vars(observer)
            or getattr(call, '__func__', call) is not _RESIDENT_INTERVAL_CALL):
        return None
    if type(observer) is CallbackObserver:
        observe = observer.observe
        if ('observe' in vars(observer)
                or getattr(observe, '__func__', observe) is not _CALLBACK_OBSERVE):
            return None
    interval = observer.interval
    if isinstance(interval, bool) or not isinstance(interval, Integral):
        raise TypeError("interval must be a positive integer")
    if interval <= 0:
        raise ValueError("interval must be a positive integer")
    return int(interval)


def due_observers(observers, completed_step):
    """Yield callbacks in registration order without skipping opaque code."""
    for observer in observers:
        interval = scheduled_interval(observer)
        if interval is None or completed_step % interval == 0:
            yield observer
