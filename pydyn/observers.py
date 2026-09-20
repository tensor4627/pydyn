"""Observer classes for simulation and minimization monitoring."""

import sys
from datetime import datetime
from pathlib import Path
from numbers import Integral

import cupy as cp
from ase.io import write


def initialize_observers(observers):
    """Initialize observers that provide an initialize() hook."""
    for obs in observers:
        initialize = getattr(obs, "initialize", None)
        if initialize is not None:
            initialize()


def notify_observers(observers, driver):
    """Notify all observer callables with a simulation-like driver."""
    for obs in observers:
        obs(driver)


def finalize_observers(observers):
    """Finalize observers that provide a finalize() hook."""
    for obs in observers:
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


def _ensure_parent(filename):
    path = Path(filename)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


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

    def initialize(self):
        """Open the log file and write the header."""
        super().initialize()
        try:
            _ensure_parent(self.filename)
            self.file = open(self.filename, "w")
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

    def observe(self, sim):
        atoms = sim.state.to_atoms()
        _ensure_parent(self.filename)
        append = self.append or self._has_written
        write(self.filename, atoms, format=self.file_format, append=append)
        self._has_written = True


class CheckpointWriter(Observer):
    """Overwrite a single-frame checkpoint with the current atomic state."""

    def __init__(self, filename, interval=100, file_format="extxyz"):
        super().__init__(interval)
        self.filename = filename
        self.file_format = file_format

    def observe(self, sim):
        atoms = sim.state.to_atoms()
        _ensure_parent(self.filename)
        write(self.filename, atoms, format=self.file_format, append=False)


# Original implementations eligible for native execution.
_RESIDENT_INTERVAL_CALL = Observer.__call__
