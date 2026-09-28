"""Explicit two-carbon engineering fixtures; not production sampling defaults."""
from pathlib import Path

import torch
from torch import nn

from pydyn.sampling.base.artifact import export_model_bundle, representative_inputs_from_atoms
from pydyn.sampling.base.bias import MetaDGaussianBias, WTMetaDGaussianBias
from pydyn.sampling.base.combine import CVOnlyProcedure, MetaDProcedure, WTMetaDProcedure
from pydyn.sampling.base.neighbor import PCVectorLB
from pydyn.sampling.base.opes import OPESProcedure
from pydyn.sampling.runtime import SamplingConfig


class PairDistance(nn.Module):
    def __init__(self):
        super().__init__()
        self.vectors = PCVectorLB()

    def forward(self, pos, cell, side_array):
        distances = torch.linalg.vector_norm(self.vectors(pos, cell, side_array), dim=1)
        return (distances.sum() / torch.ones_like(distances).sum().clamp(min=1)).reshape(1)


class PairCV(CVOnlyProcedure):
    def __init__(self):
        super().__init__({})
        self.cv_dim = 1
        self.distance = PairDistance()

    def _cal_cv(self, pos, cell, side_array):
        return self.distance(pos, cell, side_array)


class PairUmbrella(MetaDProcedure):
    def __init__(self):
        super().__init__({})
        self.cv_dim = 1
        self.distance = PairDistance()

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        cv = self.distance(pos, cell, side_array)
        return 0.1 * (cv - 0.8).square().sum() + 0 * (pos.sum() + cell.sum()), cv.detach()


class PairMetaD(WTMetaDProcedure):
    def __init__(self, well_tempered=False):
        super().__init__({})
        self.cv_dim = 1
        self.distance = PairDistance()
        args = dict(sigma=torch.tensor([0.15], dtype=torch.double),
                    weight=torch.tensor([0.001], dtype=torch.double),
                    scale=torch.ones(1, dtype=torch.double))
        self.hills = (WTMetaDGaussianBias(**args, temp=300.0, bias_factor=8.0)
                      if well_tempered else MetaDGaussianBias(**args))

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        cv = self.distance(pos, cell, side_array)
        return self.hills(cv, cv_traj, bias_traj) + 0 * (pos.sum() + cell.sum()), cv.detach()


class PairOPES(OPESProcedure):
    def __init__(self):
        super().__init__({"Settings": {"cv_size": 1}, "OPES": {
            "mode": "METAD", "temperature": 300.0, "barrier": 0.2,
            "bias_factor": 8.0, "pace": 2, "sigma": [0.15], "fixed_sigma": True,
            "compression_threshold": 1.0, "recursive_merge": True,
            "periodic_min": [0.0], "periodic_max": [0.0], "calc_work": True}})
        self.distance = PairDistance()

    def _cal_cv(self, pos, cell, side_array):
        return self.distance(pos, cell, side_array)


MODES = ("cvonly", "static", "metad", "wtmetad", "opes")
STRUCTURE = Path(__file__).parent / "data" / "sampling_pair.xyz"


def fixture_config(mode):
    return SamplingConfig(mode, (6, 6), 1, 3.0, 8, history_capacity=32,
                            deposit_interval=2 if mode in ("metad", "wtmetad") else None,
                            kernel_capacity=8)


def make_bundle(root, mode, device="cpu", dual=False, inductor_configs=None):
    from ase.io import read
    config = fixture_config(mode)
    model = {"cvonly": PairCV, "static": PairUmbrella, "opes": PairOPES}.get(mode)
    model = (model() if model else PairMetaD(mode == "wtmetad")).double().to(device).eval()
    inputs = representative_inputs_from_atoms(model, read(STRUCTURE), route=config.route,
        neighbor_rc=3.0, history_capacity=32, opes_capacity=8, device=device)
    bundle = export_model_bundle(model, inputs, Path(root) / mode, route=config.route,
        formats=("torchscript", "aoti") if dual else ("torchscript",),
        deployment_backend="aoti" if dual else "torchscript", neighbor_rc=3.0,
        max_neighbors=8, build_source=__file__, structure=STRUCTURE,
        inductor_configs=inductor_configs,
        scientific_metadata={"atomic_numbers": [6, 6], "sampling_mode": mode, "engineering_fixture": True,
            "cv_components": [{"name": "mean_neighbor_distance", "unit": "angstrom",
                "level": "structure", "shape": [1], "reducer": "mean_directed_edges",
                "periodic": False, "atom_order": [0, 1]}]})
    return bundle, config, inputs
