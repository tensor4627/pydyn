"""Keep unrelated cyclic CUDA resource destructors outside graph capture."""
from contextlib import contextmanager
import gc


@contextmanager
def capture_guard(graph):
    # Cyclic GC can cudaFree an old graph/pool while a new stream is capturing.
    # Reference-counted temporaries still use the capture-owned allocator.
    enabled = gc.isenabled()
    if enabled:
        gc.disable()
    try:
        graph.begin()
        try:
            yield
        except BaseException:
            try:
                graph.end()
            except Exception:
                pass  # Preserve the original body error after aborting capture.
            raise
        graph.end()
    finally:
        if enabled:
            gc.enable()
