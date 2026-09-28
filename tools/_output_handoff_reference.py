"""Frozen 8bba690 individual DLPack output transfers."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from pydyn.forces.ml import torch_to_cupy
from pydyn.forces.properties import POTENTIAL_ENERGY, FORCES, VIRIAL

def individual_set_results(self, values):
    device = values["virial"].device
    stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    virial_order = getattr(self, "_virial_order", None)
    if (virial_order is None or virial_order.device != device
            or getattr(self, "_virial_order_stream", None) != stream):
        virial_order = torch.tensor([0, 3, 4, 6, 1, 5, 7, 8, 2], device=device)
        self._virial_order = virial_order
        self._virial_order_stream = stream
    self.results = {POTENTIAL_ENERGY: torch_to_cupy(values["bias"]),
                    FORCES: torch_to_cupy(values["forces"]),
                    VIRIAL: torch_to_cupy(values["virial"][virial_order].reshape(3, 3))}

@contextmanager
def handoff_path(path):
    from pydyn.sampling.integrations.pydyn import PyGASForceModel
    if path == 'individual':
        with patch.object(PyGASForceModel, '_set_results', new=individual_set_results):
            yield
    elif path == 'grouped':
        yield
    else:
        raise ValueError(path)
