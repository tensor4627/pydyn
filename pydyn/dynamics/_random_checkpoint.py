"""Value-state checkpointing for checked CuPy cuRAND generators."""

import cupy as cp
from cupy_backends.cuda.libs import curand
import numpy as np


def _buffer(generator):
    bit_generator = generator.bit_generator
    # CUDA's verified state structs contain numeric fields only. CuPy's
    # state() returns a device pointer, so use its owned byte storage.
    layouts = {cp.random.XORWOW: (48, slice(36, 40)),
               cp.random.MRG32k3a: (48, slice(36, 40)),
               cp.random.Philox4x3210: (64, slice(0, 0))}
    layout = layouts.get(type(bit_generator))
    if layout is None:
        raise TypeError("Unsupported CuPy checkpoint bit generator")
    size, padding = layout
    buffer = getattr(bit_generator, "_state", None)
    count = bit_generator._state_size()
    if (type(buffer) is not cp.ndarray or buffer.shape != (count * size,)
            or buffer.dtype != np.int8 or not buffer.flags.c_contiguous):
        raise TypeError("Unsupported CuPy checkpoint RNG storage")
    return buffer, padding, {
        "bit_generator": type(bit_generator).__name__,
        "cupy": cp.__version__, "curand": curand.getVersion(), "record_size": size,
    }


def cuda_generator_state(generator):
    buffer, padding, layout = _buffer(generator)
    values = cp.asnumpy(buffer)
    # Alignment bytes are not part of the generator state.
    values.reshape(-1, layout["record_size"])[:, padding] = 0
    return {"layout": layout, "values": values}


def load_cuda_generator_state(generator, payload):
    buffer, _, layout = _buffer(generator)
    values = payload["values"]
    if (set(payload) != {"layout", "values"} or payload["layout"] != layout
            or not isinstance(values, np.ndarray) or values.dtype != buffer.dtype
            or values.shape != buffer.shape):
        raise ValueError("Checkpoint CuPy random generator layout differs")
    cp.copyto(buffer, cp.asarray(values))
