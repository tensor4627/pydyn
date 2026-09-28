import math
import torch

class Bias(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def _float_buffer(buffer: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return buffer.to(device=ref.device, dtype=ref.dtype)

    @staticmethod
    def _index_buffer(buffer: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return buffer.to(device=ref.device)

class MetaDGaussianBias(Bias):
    def __init__(self,sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,clamp_factor:float=5):
        super().__init__()
        self.register_buffer("sigma",sigma.flatten())
        self.register_buffer("weight",weight.flatten())
        self.register_buffer("scale",scale.flatten())
        self.register_buffer("sigma2",self.sigma**2)
        self.clamp = clamp_factor**2
        self.register_buffer("valuable_cv_idx", self.scale.nonzero().reshape(-1))
        self.register_buffer("val_sigma", self.sigma[self.valuable_cv_idx])
        self.register_buffer("val_sigma2", self.val_sigma**2)

    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["MetaDGaussianBias"]:
            scale = dicts["MetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones_like(dicts["MetaDGaussianBias"]["sigma"]).flatten()
        if "clamp_factor" in dicts["MetaDGaussianBias"]:
            clamp = dicts["MetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["MetaDGaussianBias"]["sigma"],
            weight = dicts["MetaDGaussianBias"]["weight"],
            scale = scale,            
            clamp_factor = clamp)
    
    def get_sigma(self):
        return self.sigma
    
    def gaussian_clamp(self,gaussians):
        countable_gaussians_mask = gaussians<self.clamp
        countable_gaussians = gaussians[countable_gaussians_mask]
        return countable_gaussians, countable_gaussians_mask

    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_val_delta_cv = safe_delta_cv[:,valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        # gaussians, countable_gaussians_mask = self.gaussian_clamp(gaussians)
        ord_biases = weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class MetaDPDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,pdl:torch.Tensor,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,clamp_factor)
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0",torch.mean(self.pdl,1))
        self.register_buffer("smax",self.pdl[:,1]-self.pdl[:,0])

    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["MetaDGaussianBias"]:
            scale = dicts["MetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones_like(dicts["MetaDGaussianBias"]["sigma"]).flatten()
        if "clamp_factor" in dicts["MetaDGaussianBias"]:
            clamp = dicts["MetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["MetaDGaussianBias"]["sigma"],
            weight = dicts["MetaDGaussianBias"]["weight"],
            scale = scale,
            pdl = dicts["MetaDGaussianBias"]["cv_wrap"],        
            clamp_factor = clamp)

    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        s0 = self._float_buffer(self.s0, cv)
        smax = self._float_buffer(self.smax, cv)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_delta_cv_pd = safe_delta_cv-smax*torch.round((safe_delta_cv-s0)/smax)
        safe_val_delta_cv = safe_delta_cv_pd[:,valuable_cv_idx]
        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        # gaussians, _ = self.gaussian_clamp(gaussians)
        ord_biases = weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class WTMetaDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,clamp_factor)
        self.bias_factor = bias_factor
        self.temper = temp
        self.kb = 8.617343E-5 #eV/K


    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["WTMetaDGaussianBias"]:
            scale = dicts["WTMetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones_like(dicts["WTMetaDGaussianBias"]["sigma"]).flatten()
        if "clamp_factor" in dicts["WTMetaDGaussianBias"]:
            clamp = dicts["WTMetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["WTMetaDGaussianBias"]["sigma"],
            weight = dicts["WTMetaDGaussianBias"]["weight"],
            scale = scale,            
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            clamp_factor = clamp)

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()
    

class FFWTPDMetaDGaussianBias(WTMetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,pdl:torch.Tensor,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,temp,bias_factor,clamp_factor)
        self.kb = 8.617343E-5 #eV/K
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0", torch.mean(self.pdl,1))
        self.register_buffer("smax", self.pdl[:,1]-self.pdl[:,0])


    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["WTMetaDGaussianBias"]:
            scale = dicts["WTMetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones_like(dicts["WTMetaDGaussianBias"]["sigma"]).flatten()
        if "clamp_factor" in dicts["WTMetaDGaussianBias"]:
            clamp = dicts["WTMetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["WTMetaDGaussianBias"]["sigma"],
            weight = dicts["WTMetaDGaussianBias"]["weight"],
            scale = scale,            
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            pdl = dicts["WTMetaDGaussianBias"]["cv_wrap"],
            clamp_factor = clamp)

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        s0 = self._float_buffer(self.s0, cv)
        smax = self._float_buffer(self.smax, cv)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_delta_cv_pd = safe_delta_cv-smax*torch.round((safe_delta_cv-s0)/smax) 
        safe_val_delta_cv = safe_delta_cv_pd[:,valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = weight*(torch.exp(-gaussians))
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()

class OPESGaussianBias(MetaDGaussianBias):
    def __init__(
        self,
        sigma: torch.Tensor,
        scale: torch.Tensor,
        temp,
        bias_factor: float = 20.0,
        epsilon: float = 1e-12,
        clamp_factor: float = 5.0,
        use_reweight: bool = True,
    ):
        dummy_weight = torch.ones((1,), device=sigma.device, dtype=sigma.dtype)
        super().__init__(sigma=sigma, weight=dummy_weight, scale=scale, clamp_factor=clamp_factor)
        self.bias_factor = bias_factor
        self.temper = temp
        self.use_reweight = use_reweight
        self.kb = 8.617343E-5 #eV/K
        bias_prefactor = self.kb * self.temper * (self.bias_factor - 1.0) / self.bias_factor
        eps = max(float(epsilon), 1e-18)
        self.register_buffer("beta", torch.tensor(1.0 / (self.kb * self.temper), device=sigma.device, dtype=sigma.dtype))
        self.register_buffer("bias_prefactor", torch.tensor(bias_prefactor, device=sigma.device, dtype=sigma.dtype))
        self.register_buffer("epsilon", torch.tensor(eps, device=sigma.device, dtype=sigma.dtype))

    @classmethod
    def from_dict(cls, dicts):
        cfg = dicts["OPESGaussianBias"]
        sigma = cfg["sigma"]
        if "scale" in cfg:
            scale = cfg["scale"]
        else:
            scale = torch.ones_like(sigma).flatten()
        clamp = cfg.get("clamp_factor", 5.0)
        bias_factor = cfg.get("bias_factor", 20.0)
        temp = cfg["temp"]
        use_reweight = cfg.get("use_reweight", True)
        if "epsilon" in cfg:
            epsilon = cfg["epsilon"]
        elif "barrier" in cfg:
            kb = 8.617343E-5
            pref = kb * temp * (bias_factor - 1.0) / bias_factor
            epsilon = math.exp(-cfg["barrier"] / max(pref, 1e-18))
        else:
            epsilon = 1e-12
        return cls(
            sigma=sigma,
            scale=scale,
            temp=temp,
            bias_factor=bias_factor,
            epsilon=epsilon,
            clamp_factor=clamp,
            use_reweight=use_reweight,
        )

    def _gaussian_arg(self, cv: torch.Tensor, cv_traj: torch.Tensor) -> torch.Tensor:
        safe_delta_cv = cv_traj - cv.unsqueeze(0)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        safe_val_delta_cv = safe_delta_cv[:, valuable_cv_idx]
        multi_dim_gaussians = safe_val_delta_cv**2 / (2 * val_sigma2)
        return torch.sum(multi_dim_gaussians, 1)

    def _align_histories(self, cv_traj: torch.Tensor, bias_traj: torch.Tensor):
        hist_bias = bias_traj.reshape(-1)
        if cv_traj.shape[0] > hist_bias.shape[0]:
            hist_cv = cv_traj[:hist_bias.shape[0], :]
        else:
            hist_cv = cv_traj
            hist_bias = hist_bias[:cv_traj.shape[0]]
        return hist_cv, hist_bias

    def _estimate_probability(self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor) -> torch.Tensor:
        if cv_traj.shape[0] == 0:
            return torch.zeros((), device=cv.device, dtype=cv.dtype)
        if self.valuable_cv_idx.numel() == 0:
            return torch.zeros((), device=cv.device, dtype=cv.dtype)

        hist_cv, hist_bias = self._align_histories(cv_traj, bias_traj)
        if hist_cv.shape[0] == 0:
            return torch.zeros((), device=cv.device, dtype=cv.dtype)

        gaussians = self._gaussian_arg(cv, hist_cv)
        kernels = torch.exp(-gaussians)
        epsilon = self._float_buffer(self.epsilon, cv)
        if self.use_reweight:
            beta = self._float_buffer(self.beta, cv)
            log_weights = beta * hist_bias
            log_weights = log_weights - torch.max(log_weights)
            weights = torch.exp(log_weights)
        else:
            weights = torch.ones_like(kernels)
        norm = torch.sum(weights) + epsilon
        return torch.sum(weights * kernels) / norm

    def forward(self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor) -> torch.Tensor:
        p_hat = self._estimate_probability(cv, cv_traj, bias_traj)
        bias_prefactor = self._float_buffer(self.bias_prefactor, cv)
        epsilon = self._float_buffer(self.epsilon, cv)
        return bias_prefactor * (torch.log(p_hat + epsilon) - torch.log(epsilon))

class OPESPDGaussianBias(OPESGaussianBias):
    def __init__(
        self,
        sigma: torch.Tensor,
        scale: torch.Tensor,
        temp,
        pdl: torch.Tensor,
        bias_factor: float = 20.0,
        epsilon: float = 1e-12,
        clamp_factor: float = 5.0,
        use_reweight: bool = True,
    ):
        super().__init__(sigma, scale, temp, bias_factor, epsilon, clamp_factor, use_reweight)
        self.register_buffer("pdl", pdl.reshape(-1, 2))
        self.register_buffer("s0", torch.mean(self.pdl, 1))
        self.register_buffer("smax", self.pdl[:, 1] - self.pdl[:, 0])

    @classmethod
    def from_dict(cls, dicts):
        cfg = dicts["OPESGaussianBias"]
        sigma = cfg["sigma"]
        if "scale" in cfg:
            scale = cfg["scale"]
        else:
            scale = torch.ones_like(sigma).flatten()
        clamp = cfg.get("clamp_factor", 5.0)
        bias_factor = cfg.get("bias_factor", 20.0)
        temp = cfg["temp"]
        use_reweight = cfg.get("use_reweight", True)
        if "epsilon" in cfg:
            epsilon = cfg["epsilon"]
        elif "barrier" in cfg:
            kb = 8.617343E-5
            pref = kb * temp * (bias_factor - 1.0) / bias_factor
            epsilon = math.exp(-cfg["barrier"] / max(pref, 1e-18))
        else:
            epsilon = 1e-12
        return cls(
            sigma=sigma,
            scale=scale,
            temp=temp,
            pdl=cfg["cv_wrap"],
            bias_factor=bias_factor,
            epsilon=epsilon,
            clamp_factor=clamp,
            use_reweight=use_reweight,
        )

    def _gaussian_arg(self, cv: torch.Tensor, cv_traj: torch.Tensor) -> torch.Tensor:
        safe_delta_cv = cv_traj - cv.unsqueeze(0)
        s0 = self._float_buffer(self.s0, cv)
        smax = self._float_buffer(self.smax, cv)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        safe_delta_cv_pd = safe_delta_cv - smax * torch.round((safe_delta_cv - s0) / smax)
        safe_val_delta_cv = safe_delta_cv_pd[:, valuable_cv_idx]
        multi_dim_gaussians = safe_val_delta_cv**2 / (2 * val_sigma2)
        return torch.sum(multi_dim_gaussians, 1)


class FlexibleWallBias(Bias):
    def __init__(self, lowerbound:torch.Tensor, upbound:torch.Tensor,lowerk:torch.Tensor, upk:torch.Tensor,lstep:torch.Tensor,rstep:torch.Tensor,interval:int,lgrow:int=0,ugrow:int=0):
        super().__init__()
        self.register_buffer("lowerbound", lowerbound)
        self.register_buffer("upbound", upbound)
        self.register_buffer("lowerk", lowerk)
        self.register_buffer("upk", upk)
        self.register_buffer("lstep", lstep)
        self.register_buffer("rstep", rstep)
        self.interval = interval
        self.lgrow = lgrow
        self.ugrow = ugrow
        self.step_count = 0
        
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            dicts["FlexibleWallBias"]["lb"],
            dicts["FlexibleWallBias"]["ub"],
            dicts["FlexibleWallBias"]["lk"],
            dicts["FlexibleWallBias"]["uk"],
            dicts["FlexibleWallBias"]["lstep"],
            dicts["FlexibleWallBias"]["ustep"],
            dicts["FlexibleWallBias"]["interval"],
            lgrow = dicts["FlexibleWallBias"]["lgrow"],
            ugrow = dicts["FlexibleWallBias"]["ugrow"],)
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        lowerbound = self._float_buffer(self.lowerbound, cv)
        upbound = self._float_buffer(self.upbound, cv)
        lowerk_base = self._float_buffer(self.lowerk, cv)
        upk_base = self._float_buffer(self.upk, cv)
        lstep = self._float_buffer(self.lstep, cv)
        rstep = self._float_buffer(self.rstep, cv)
        lower = lowerbound+cv_traj.shape[0]*lstep
        uper = upbound+cv_traj.shape[0]*rstep
        lowerk = lowerk_base*(1+cv_traj.shape[0]*self.lgrow)
        upk = upk_base*(1+cv_traj.shape[0]*self.ugrow)
        biasl = 0.5*lowerk*torch.minimum(cv-lower,torch.zeros_like(cv))**2
        biasr = 0.5*upk*torch.minimum(uper-cv,torch.zeros_like(cv))**2
        return (biasl+biasr).sum()
