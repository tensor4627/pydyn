"""Small source-backed OPES models shared by scripted tests and smoke checks."""

import torch

from pydyn.sampling.base.opes import OPESProcedure, OPESRectangularRegion


class CartesianOPES(OPESProcedure):
    def _cal_cv(self, pos, cell, side_array):
        return pos[0, : self.cv_size] + cell.sum() * 0.0


class FloodingCartesianOPES(CartesianOPES):
    def __init__(self, config):
        super().__init__(config)
        self.excluded_region = OPESRectangularRegion(
            torch.tensor([-0.2]), torch.tensor([0.2])
        )
        self.target_region = OPESRectangularRegion(
            torch.tensor([0.8]), torch.tensor([1.2])
        )

    def _cal_excluded_region(self, cv):
        return self.excluded_region(cv)

    def _cal_status(self, cv):
        return self.target_region(cv).to(torch.int64)

    def _cal_committor(self, cv):
        return self.target_region(cv).reshape(1)
