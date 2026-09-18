import torch
from pydyn.sampling.base.bias import *
from typing import Dict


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
        raise ValueError("Unsupported cv_internal_dtype: " + value)
    return True, value


def _parse_base_attrs(dicts: dict) -> dict:
    settings = dicts.get("Settings", {})
    info = dicts.get("Info", {})
    use_internal, internal_dtype = _parse_internal_dtype(settings.get("cv_internal_dtype", None))
    result: dict = {
        "bias_cutoff": info.get("bias_cutoff", 1e-42),
        "bias_upbound": info.get("bias_upbound", 1e84),
        "use_cv_internal_dtype": use_internal,
        "cv_internal_dtype": internal_dtype,
        "reschedule_idx": torch.tensor([0, 4, 8, 1, 2, 5, 3, 6, 7], dtype=torch.long),
    }
    return result


class MetaDProcedure(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", torch.tensor([0, 4, 8, 1, 2, 5, 3, 6, 7], dtype=torch.long))
        self.bias_cutoff: float = attrs["bias_cutoff"]
        self.bias_upbound: float = attrs["bias_upbound"]
        self.use_cv_internal_dtype: bool = attrs["use_cv_internal_dtype"]
        self.cv_internal_dtype: torch.dtype = attrs["cv_internal_dtype"]
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError

    def _clamp_metad_bias(self, metad_bias: torch.Tensor) -> torch.Tensor:
        min_bound = self.bias_cutoff
        max_bound = self.bias_upbound
        if metad_bias.dtype == torch.float32:
            if min_bound < -3.4028234663852886e38:
                min_bound = -3.4028234663852886e38
            if max_bound > 3.4028234663852886e38:
                max_bound = 3.4028234663852886e38
        return torch.clamp(metad_bias, min=min_bound, max=max_bound)-self.bias_cutoff
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
            calc_cv_traj = cv_traj.to(dtype=self.cv_internal_dtype)
        else:
            calc_positions = positions
            calc_cell = cell
            calc_cv_traj = cv_traj

        metad_bias,now_cv = self._cal_bias(calc_positions,calc_cell,side_array,calc_cv_traj)
        metad_bias = self._clamp_metad_bias(metad_bias)
        metad_bias.backward()
        forces = (-positions.grad).to(dtype=out_dtype)
        virial = (cell.T @ (-cell.grad)).to(dtype=out_dtype)
        bias = metad_bias.detach().clone().to(dtype=out_dtype)

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv.to(dtype=out_dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class AddForce(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", attrs["reschedule_idx"])
        self.bias_cutoff: float = attrs["bias_cutoff"]
        self.bias_upbound: float = attrs["bias_upbound"]
        self.cv_size: int = dicts["Settings"]["cv_size"]

    # overload _cal_bias to define your compute graph
    def _add_force(self,pos,cell):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        # cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]
        idx = input_dicts["saved_cv_nums"]
        forces,virial = self._add_force(positions,cell)

        input_dicts["cv_now"]=torch.zeros((self.cv_size,),device=positions.device,dtype=positions.dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]= torch.tensor(0.,device=positions.device,dtype=positions.dtype)
        
        return input_dicts
    
class WTMetaDProcedure(MetaDProcedure):
    def __init__(self, dicts):
        super().__init__(dicts)
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj,bias_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]
        bias_traj = input_dicts["bias_traj"][:input_dicts["saved_cv_nums"]]

        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
            calc_cv_traj = cv_traj.to(dtype=self.cv_internal_dtype)
            calc_bias_traj = bias_traj.to(dtype=self.cv_internal_dtype)
        else:
            calc_positions = positions
            calc_cell = cell
            calc_cv_traj = cv_traj
            calc_bias_traj = bias_traj

        metad_bias,now_cv= self._cal_bias(calc_positions,calc_cell,side_array,calc_cv_traj,calc_bias_traj)
        metad_bias = self._clamp_metad_bias(metad_bias)
        metad_bias.backward()
        forces = (-positions.grad).to(dtype=out_dtype)
        virial = (cell.T @ (-cell.grad)).to(dtype=out_dtype)
        bias = metad_bias.detach().clone().to(dtype=out_dtype)

        now_cv = now_cv.view(-1).to(dtype=out_dtype)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class TorchPathSampling(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", attrs["reschedule_idx"])
    
    # overload _cal_bias to define your compute graph
    def _cal_commitor(self,pos,cell,side_array):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone()#.requires_grad_(True)
        cell = input_dicts["cell"].clone()#.requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        
        status,commitor = self._cal_commitor(positions,cell,side_array)
        input_dicts["commitor"]=commitor
        input_dicts["status"]=status

        return input_dicts

class CVOnlyProcedure(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", torch.tensor([0, 4, 8, 1, 2, 5, 3, 6, 7], dtype=torch.long))
        self.bias_cutoff: float = attrs["bias_cutoff"]
        self.bias_upbound: float = attrs["bias_upbound"]
        self.use_cv_internal_dtype: bool = attrs["use_cv_internal_dtype"]
        self.cv_internal_dtype: torch.dtype = attrs["cv_internal_dtype"]
    
    # overload _cal_cv to define your compute graph
    def _cal_cv(self,pos,cell,side_array):
        raise NotImplementedError

    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone()
        cell = input_dicts["cell"].clone()
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)

        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
        else:
            calc_positions = positions
            calc_cell = cell

        now_cv = self._cal_cv(calc_positions,calc_cell,side_array)

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv.to(dtype=out_dtype)
        # default forces and virial are zeros, since this module only calculates CVs
        input_dicts["forces"]=torch.zeros_like(positions)
        input_dicts["virial"]=torch.zeros((9,),device=positions.device,dtype=out_dtype)
        input_dicts["bias"]=torch.zeros((),device=positions.device,dtype=out_dtype)
        
        return input_dicts
