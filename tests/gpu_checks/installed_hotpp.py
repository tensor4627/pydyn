"""Installed-wheel acceptance, run with python -I outside the source tree."""
import gc
import hashlib
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import cupy as cp
import hotpp
import numpy as np
import torch
import pydyn
from pydyn.dynamics import _native_device, _native_npt
from pydyn.neighbors import libneighbor


def check_backend(helpers, weights, backend):
    sim, provider = helpers["make"](weights, backend, npt=True, compile_model=backend == "flash", compensated=False)
    report = sim.prepare(backend="device")
    if (report["execution_type"] != "resident" or provider.runtime.backend != backend
            or f"HotPP {backend} CUDA Graph" not in report["native_fragments"]):
        raise RuntimeError(f"Unexpected execution route: {report}")
    plan = sim._execution_plan.resident_execution
    sim.run(4)
    torch.cuda.synchronize()
    if not (plan.program.hotpp_replays == plan.program.force_calls == 5
            and sim.step_count == plan.program.committed_step == 4
            and provider.runtime.captures == 0):
        raise RuntimeError("Expected five resident graph replays and four completed steps")
    if backend == "flash" and "hotpp.native_cuda" in sys.modules:
        raise RuntimeError("Flash imported the optional native backend")
    if backend == "native_cuda":
        if not report["hotpp_native_bridge"] or not plan.hotpp.replay.graph.raw_cuda_graph_exec():
            raise RuntimeError("Native CUDA bridge or graph missing")
        library = Path(provider.runtime.native._lib._name)
        print(library, hashlib.sha256(library.read_bytes()).hexdigest())
    reference, _ = helpers["fp64"](weights, sim.state)
    errors = {}
    for field, name, limit in (("energy", "energy", 1e-4 * sim.state.N),
                               ("physical_force", "forces", 1e-3),
                               ("physical_virial", "virial", 1e-3 * sim.state.N)):
        value = cp.asnumpy(plan.arrays[field])
        expected = reference[name].reshape(value.shape)
        np.testing.assert_allclose(value, expected, atol=limit, rtol=0, equal_nan=False)
        errors[name] = float(np.max(np.abs(value - expected)))
    print(f"PASS {backend} resident NPT, 4 steps, 5 replays, max errors {errors}", flush=True)
    sim.finalize()


def main():
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(), torch.__version__, cp.__version__)
    for module in (torch, cp, hotpp, pydyn, libneighbor, _native_device, _native_npt):
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f"Module outside active environment: {path}")
        print(path, hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix == ".so" else "")
    helpers = runpy.run_path(str(Path(__file__).with_name("hotpp_resident.py")))
    with TemporaryDirectory() as directory:
        weights = helpers["_save_weights"](Path(directory), 64)
        major, _ = torch.cuda.get_device_capability()
        backends = ("flash", "native_cuda") if major >= 8 else ("native_cuda",)
        for backend in backends:
            print(f"Checking {backend} ...", flush=True)
            check_backend(helpers, weights, backend)
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
