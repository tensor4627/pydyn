import torch

from pydyn.sampling.base.linalg import inverse_3x3


def _parse_internal_dtype(value):
    if value is None:
        return False, torch.float32
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("", "none", "null", "false", "off"):
            return False, torch.float32
        if lower in ("float32", "float", "torch.float32", "torch.float"):
            return True, torch.float32
        if lower in ("float64", "double", "torch.float64", "torch.double"):
            return True, torch.float64
        raise ValueError("Unsupported internal_dtype: " + value)
    return True, value


class PCVectorLB(torch.nn.Module):
    def __init__(self, internal_dtype=None):
        super().__init__()
        self.use_internal_dtype: bool
        self.internal_dtype: torch.dtype
        self.use_internal_dtype, self.internal_dtype = _parse_internal_dtype(internal_dtype)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(internal_dtype=dicts["Settings"].get("cv_internal_dtype", None))
    
    def forward(self,pos:torch.Tensor,cell:torch.Tensor,side_array:torch.Tensor):
        out_dtype = pos.dtype
        if self.use_internal_dtype:
            pos = pos.to(dtype=self.internal_dtype)
            cell = cell.to(dtype=self.internal_dtype)
        d_cell = cell.detach()
        inv_cell = inverse_3x3(d_cell)
        side_start = side_array[:,0]
        side_end = side_array[:,1]
        disvec = pos[side_end]-pos[side_start]
        fractional_delta = torch.matmul(disvec, inv_cell)
        fractional_delta = fractional_delta - torch.round(fractional_delta).detach()
        pcvec = torch.matmul(fractional_delta, cell)

        return pcvec.to(dtype=out_dtype)
    

class PCVectorTypesFilter(torch.nn.Module):
    def __init__(self,numbers,bonds, internal_dtype=None):
        super().__init__()
        self.register_buffer("atomic_numbers", numbers.to(torch.long)) #shape = n_atoms
        self.register_buffer("bonds", bonds.to(torch.long))
        self.use_internal_dtype: bool
        self.internal_dtype: torch.dtype
        self.use_internal_dtype, self.internal_dtype = _parse_internal_dtype(internal_dtype)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            dicts["Info"]["atomic_numbers"],
            dicts["Info"]["valuable_bonds_numbers"],
            internal_dtype=dicts["Settings"].get("cv_internal_dtype", None),
        )
    
    def forward(self,pos:torch.Tensor,cell:torch.Tensor,side_array:torch.Tensor):
        out_dtype = pos.dtype
        if self.use_internal_dtype:
            pos = pos.to(dtype=self.internal_dtype)
            cell = cell.to(dtype=self.internal_dtype)
        bond_number = self.atomic_numbers[side_array]
        vbonds_mask = (bond_number.unsqueeze(1)==self.bonds.unsqueeze(0)).all(dim=2).any(dim=1)
        filter_side_array = side_array[vbonds_mask]
        d_cell = cell.detach()
        inv_cell = inverse_3x3(d_cell)
        side_start = filter_side_array[:,0]
        side_end = filter_side_array[:,1]
        disvec = pos[side_end]-pos[side_start]
        fractional_delta = torch.matmul(disvec, inv_cell)
        fractional_delta = fractional_delta - torch.round(fractional_delta).detach()
        # Use the detached cell only to select the periodic image.  Rebuild the
        # Cartesian vector with the live cell so autograd retains the physical
        # box derivative (virial contribution).
        pcvec = torch.matmul(fractional_delta, cell)
        return pcvec.to(dtype=out_dtype),filter_side_array
