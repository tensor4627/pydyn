"""Serial output checks and per-call virial indices for paired regressions."""
from contextlib import contextmanager


def serial_finite_outputs(values):
    import torch
    for name, value in values.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite bias output: {name}")


def uncached_set_results(self, values):
    import torch
    from pydyn.sampling.integrations.pydyn import torch_to_cupy
    from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL
    order = torch.tensor([0, 3, 4, 6, 1, 5, 7, 8, 2], device=values['virial'].device)
    self.results = {POTENTIAL_ENERGY: torch_to_cupy(values['bias']),
                    FORCES: torch_to_cupy(values['forces']),
                    VIRIAL: torch_to_cupy(values['virial'][order].reshape(3, 3))}


@contextmanager
def output_path(path):
    from pydyn.sampling import runtime
    from pydyn.sampling.integrations.pydyn import PyGASForceModel
    if path not in ('batched', 'serial'):
        raise ValueError('unknown sampling output path')
    check, setter = runtime._check_finite_outputs, PyGASForceModel._set_results
    try:
        if path == 'serial':
            runtime._check_finite_outputs = serial_finite_outputs
            PyGASForceModel._set_results = uncached_set_results
        yield
    finally:
        runtime._check_finite_outputs = check
        PyGASForceModel._set_results = setter
