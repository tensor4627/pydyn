"""Small linear-algebra kernels that remain explicit in exported graphs."""

from __future__ import annotations

import torch


def inverse_3x3(matrix: torch.Tensor) -> torch.Tensor:
    """Return the inverse of one or more 3x3 row-vector cell matrices.

    Writing the adjugate explicitly avoids the multi-output ``linalg_inv_ex``
    operator in AOTAutograd joint graphs while retaining gradients when the
    input itself is live.
    """
    row0 = matrix[..., 0, :]
    row1 = matrix[..., 1, :]
    row2 = matrix[..., 2, :]
    col0 = torch.cross(row1, row2, dim=-1)
    col1 = torch.cross(row2, row0, dim=-1)
    col2 = torch.cross(row0, row1, dim=-1)
    determinant = torch.sum(row0 * col0, dim=-1)
    adjugate = torch.stack((col0, col1, col2), dim=-1)
    return adjugate / determinant.unsqueeze(-1).unsqueeze(-1)
