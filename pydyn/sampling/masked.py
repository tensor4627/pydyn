"""PyDyn-owned fixed-capacity sampling models; upstream ABI v1 is unchanged."""
from typing import Dict
import torch
from .base.neighbor import PCVectorLB


class MaskedMeanDistanceUmbrella(torch.nn.Module):
    """Mean directed MIC-edge distance with explicitly masked padding."""
    __constants__ = ['neighbor_protocol', 'center', 'stiffness']
    neighbor_protocol: str

    def __init__(self, center: float, stiffness: float):
        super().__init__()
        import math
        if not math.isfinite(center) or not math.isfinite(stiffness) or stiffness < 0:
            raise ValueError('Finite center and nonnegative finite stiffness required')
        self.neighbor_protocol = 'masked_pairs_v1'
        self.center = float(center)
        self.stiffness = float(stiffness)
        self.vectors = PCVectorLB(internal_dtype=None)
        self.register_buffer('virial_order', torch.tensor([0,4,8,1,2,5,3,6,7], dtype=torch.int64))

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos = inputs['positions'].clone().requires_grad_(True)
        cell = inputs['cell'].clone().requires_grad_(True)
        mask = inputs['pair_mask']
        vector = self.vectors(pos, cell, inputs['side_array'])
        # Mask before taking the norm. Padding must not create a singular norm
        # derivative or sample an arbitrary physical edge.
        safe = torch.cat((torch.ones_like(vector[:, :1]), torch.zeros_like(vector[:, 1:])), dim=1)
        vector = torch.where(mask.unsqueeze(-1), vector, safe)
        lengths = torch.linalg.vector_norm(vector, dim=1)
        total = torch.where(mask, lengths, torch.zeros_like(lengths)).sum()
        count = inputs['pair_count'].to(dtype=pos.dtype).clamp(min=1)
        cv = (total/count).reshape(1)
        bias = .5*self.stiffness*(cv-self.center).square().sum()
        bias = bias + 0.0*(pos.sum()+cell.sum())
        bias = torch.clamp(bias, min=1e-42, max=1e84)-1e-42
        bias.backward()
        pg = pos.grad
        hg = cell.grad
        assert pg is not None and hg is not None
        result = dict(inputs)
        result['cv_now'] = cv.detach()
        result['bias'] = bias.detach().clone()
        result['forces'] = -pg
        result['virial'] = (cell.T @ (-hg)).flatten()[self.virial_order]
        return result


_ORIGINAL_FORWARD = MaskedMeanDistanceUmbrella.forward
_ORIGINAL_VECTORS = PCVectorLB.forward


def native_umbrella_parameters(model):
    """Recognize the complete maintained artifact, never just its class name."""
    import re
    if (MaskedMeanDistanceUmbrella.forward is not _ORIGINAL_FORWARD
            or PCVectorLB.forward is not _ORIGINAL_VECTORS
            or getattr(model, 'original_name', None) != 'MaskedMeanDistanceUmbrella'):
        return None
    try:
        if model.vectors.use_internal_dtype:
            return None
        center, stiffness = float(model.center), float(model.stiffness)
        reference = torch.jit.script(MaskedMeanDistanceUmbrella(center, stiffness))
        expected, actual = dict(reference.named_modules()), dict(model.named_modules())
        if expected.keys() != actual.keys():
            return None
        def code(module):
            return re.sub(r'___torch_mangle_\d+\.', '', module.code)
        if any(code(expected[k]) != code(actual[k]) for k in expected):
            return None
        wanted, values = reference.state_dict(), model.state_dict()
        if wanted.keys() != values.keys() or any(
                wanted[k].dtype != values[k].dtype or wanted[k].shape != values[k].shape
                or not torch.equal(wanted[k].to(values[k].device), values[k]) for k in wanted):
            return None
        return center, stiffness
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
