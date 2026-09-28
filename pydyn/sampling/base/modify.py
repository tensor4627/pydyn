import torch
import numpy as np
from pydyn.sampling.base.utils import WindowArray

class ModifyBase(torch.nn.Module):
    def __init__(self, device,dtype):
        self.device = device
        self.dtype = dtype
        super().__init__()
class CVPCAReschdule(torch.nn.Module):
    def __init__(self, unbias_path, k_nums,cv_dims,cv_list_start = 1,device = torch.device('cuda'),dtype = torch.double):
        super().__init__()
        try:
            unbias_cv_traj = torch.from_numpy(np.loadtxt(unbias_path)[:,cv_list_start:cv_list_start+cv_dims]).to(device).to(dtype)
        except Exception as e:
            print(e)
            raise FileExistsError("No file named"+unbias_cv_traj+"in GAS directory.")

        mean = unbias_cv_traj.mean(dim=0)
        std = unbias_cv_traj.std(dim=0)
        cv_std = (unbias_cv_traj-mean)/std

        cov_matrix = torch.mm(cv_std.T, cv_std) / (cv_std.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
        sorted_indices = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        W = eigenvectors[:, :k_nums]
        
        self.register_buffer("weight", W)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
    
    @classmethod
    def from_dict(cls, dicts):
        if "cv_begin_idx" in dicts["CVPCA"]:
            cv_begin = dicts["CVPCA"]["cv_begin_idx"]
        else:
            cv_begin = 1
        return cls(
            unbias_path = dicts["CVPCA"]["path"],
            cv_dims = dicts["Settings"]["cv_size"],
            k_nums = dicts["CVPCA"]["k"],
            cv_list_start = cv_begin,
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def forward(self,cvs:torch.Tensor):
        weight = self.weight
        cvs_std = (cvs-self.mean)/self.std
        ret = cvs_std@weight
        return ret
    
class ReweightingWTMetadNumpy:
    def __init__(self,weight,sigma,bias_factor,temper,gaussian_path,inte_point,dim=1,end=-1):
        self.gamma = bias_factor
        self.gaussian = np.expand_dims(np.loadtxt(gaussian_path,usecols=range(dim+1))[:end],-1)#(num,dim,1)
        self.w = weight
        self.sg= sigma
        self.T =temper
        self.dim = dim
        self.kb = 8.617343E-5 #eV/K
        self.inte_point = inte_point #(cv_size,p_num)
        self.delta_T = self.T*(self.gamma-1)

    def _next_bias(self,now_bias,cv:np.ndarray,idx):
        
        cv.reshape(self.dim,-1)
        delta_cv = self.gaussian[:idx,:]-np.expand_dims(cv,0)#(num,dim,p_num)
        multi_dim_gaussians = delta_cv**2/(2*self.sg)
        gaussians = np.sum(multi_dim_gaussians,1) #shape = (saved_cv_nums,cv_size,p_num)->(saved_cv_nums,p_num)
        ord_bias = np.sum(self.w*(np.exp(-gaussians)),0) #(p_num)
        well_temper = torch.exp(-now_bias/(self.kb*self.T*(self.gamma-1)))
        return well_temper*ord_bias #(p_num)


    def calculate_wt_bias(self,cv):
        bias= np.zeros((cv.shape[1],))
        for i in range(self.gaussian.shape[0]):
            bias = self._next_bias(bias,cv,i)
        return bias
    
    def log_integrate(self):
        mat = np.exp(self.gamma*self.calculate_wt_bias(self.inte_point)/(self.kb*self.delta_T))
        return np.log(np.sum(mat))
    
    def reweight_Free_Energy(self):
        primary = self.gamma*self.calculate_wt_bias(self.inte_point)/(self.kb*self.delta_T)
        parity = np.log(np.sum(primary))

        fes = (1/(self.kb*self.T))-primary+parity
        return fes
    
class PeriodicDistance(ModifyBase):
    def __init__(self,device,dtype):
        super().__init__(device,dtype)

    def forward(self,pointsA:torch.Tensor,pointsB:torch.Tensor,cell:torch.Tensor):
        return self.minimum_image_distance_triclinic(points_a=pointsA,points_b=pointsB,lattice_vectors=cell)
    
    def minimum_image_distance_triclinic(self,points_a, points_b, lattice_vectors):
        """
        计算在非正交晶格下两个点集之间的最短距离。

        参数：
        points_a: Tensor, 形状为 (N, 3)
        points_b: Tensor, 形状为 (N, 3)
        lattice_vectors: Tensor, 形状为 (3, 3)，晶格基矢量组成的矩阵

        返回：
        distances: Tensor, 形状为 (N,)
        """
        delta = points_b - points_a  # (N, 3)
        delta_frac = torch.linalg.solve(lattice_vectors.T, delta.T).T  # (N, 3)
        delta_frac = delta_frac-torch.round(delta_frac)
        delta_cart = delta_frac @ lattice_vectors  # (N, 3)
        # distances = torch.norm(delta_cart, dim=1)  # (N,)
        return delta_cart
    

class ReweightingWTMetaD:
    def __init__(self,mtbias:torch.nn.Module,gaussians_path,zone:torch.Tensor,info_dicts,device,dtype,dim):
        self.mtbias = mtbias
        self.gaussians = torch.from_numpy(np.loadtxt(gaussians_path)).to(device).to(dtype)
        self.bias_traj = self.gaussians[:,0]
        self.cv_traj = self.gaussians[:,1:]
        self.zone = zone.to(device).to(dtype)
        self.bias_zone = torch.zeros_like(self.zone)
        self.gamma = info_dicts["bias_factor"]
        self.delta_T = (self.gamma-1)*info_dicts["temper"]
        self.kb = 8.617343E-5 #eV/K
        self.dim = dim
        self.temper = info_dicts["temper"]

    def _calculate_bias_in_zone(self):
        for i,point in enumerate(self.zone):
            self.bias_zone[i] = self.mtbias(point,self.cv_traj,self.bias_traj)

    def _reweighting_1d(self):
        primary = (self.bias_zone*self.gamma/(self.kb*self.delta_T)).reshape(-1)
        exp_fx = torch.exp(primary)
        x = self.zone.reshape(-1)
        intergral = torch.trapz(exp_fx,x)
        betaF = -primary+torch.log(intergral)
        FES = self.kb*self.temper*betaF
        return FES
    
    def calculate(self):
        self._calculate_bias_in_zone()
        if self.dim ==1:
            return self._reweighting_1d()
        if self.dim>1:
            return NotImplementedError

class Repulsion(torch.nn.Module):
    def __init__(self,device,dtype,rank,k:float,cutoff:float,idxA:torch.Tensor,idxB:torch.Tensor):
        super().__init__()
        self.rep = k
        self.device = device
        self.dtype = dtype
        self.rank = rank
        self.register_buffer("idxA", idxA.to(device).to(torch.long))
        self.register_buffer("idxB", idxB.to(device).to(torch.long))
        self.cutoff = cutoff
        self.register_buffer("pair_idx", torch.cartesian_prod(self.idxA,self.idxB))

    def _find_where_have_B_in_A(self,A:torch.Tensor,B:torch.Tensor):
        # 扩展维度使得可以广播
        A_expanded = A.unsqueeze(1)  # (N,1,2)
        B_expanded = B.unsqueeze(0)  # (1,M,2)

        # 比较所有二元组（自动广播），得到 (N,M) 布尔矩阵
        matches = (A_expanded == B_expanded).all(dim=2)  # (N,M)，每个元素是True或False

        # 对每一行判断是否有匹配（True）
        exists_in_B = matches.any(dim=1)  # (N,)

        # 找出存在的A的索引
        # matching_indices = exists_in_B.nonzero(as_tuple=False).squeeze(1)
        matching_indices = exists_in_B.nonzero()[:, 0]

        return matching_indices    
    
    def forward(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        select_rows = pcvector[self._find_where_have_B_in_A(side_array,self.pair_idx),:] #self-vector neglect because there's no bond to oneself 
        distance = select_rows.norm(2,1)
        bias = 1/2*self.rep*(torch.maximum(self.cutoff-distance,torch.zeros_like(distance)))**2
        return bias.sum()
