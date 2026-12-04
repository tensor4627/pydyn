"""Old cyclic CUDA allocations must not be freed during a new capture."""
import gc
from types import SimpleNamespace

import cupy as cp
import pytest

from pydyn.dynamics._native_execution import load_native
from pydyn.dynamics._resident_execution import CapturedSegment


@pytest.mark.parametrize('enabled', (True, False))
def test_capture_defers_cyclic_cuda_destruction(enabled):
    native = load_native()
    assert native is not None
    previous_enabled, previous_threshold = gc.isenabled(), gc.get_threshold()
    gc.collect()
    active, collected, owners = [False], [], []

    class Allocation:
        def __init__(self):
            # Direct cudaMalloc/cudaFree, independent of the new graph's pool.
            self.memory = cp.cuda.Memory(8)
            self.cycle = self

        def __del__(self):
            collected.append(active[0])

    class Graph:
        def __init__(self):
            self.native = native.DeviceGraph()

        def __getattr__(self, name):
            return getattr(self.native, name)

        def begin(self):
            self.native.begin()
            active[0] = True

        def end(self):
            try:
                self.native.end()
            finally:
                active[0] = False

    values = cp.ones(4, dtype=cp.float64)

    def warm():
        cp.add(values, 0, out=values)
        owners.append(Allocation())

    def capture():
        owners.clear()
        gc.set_threshold(1, 1, 1)
        # Make collection due at an ordinary Python allocation, as in CuPy ops.
        objects = [[] for _ in range(64)]
        cp.add(values, 1, out=values)
        return values, objects

    try:
        (gc.enable if enabled else gc.disable)()
        segment = CapturedSegment(SimpleNamespace(DeviceGraph=Graph), warm, capture)
        assert gc.isenabled() == enabled
        segment.graph.launch(stream=cp.cuda.get_current_stream())
        segment.graph.synchronize()
        cp.testing.assert_array_equal(values, cp.full(4, 2.0))
        gc.collect()
        assert collected and not any(collected), collected
    finally:
        gc.set_threshold(*previous_threshold)
        (gc.enable if previous_enabled else gc.disable)()
        owners.clear()
        gc.collect()
