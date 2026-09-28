import torch
import numpy as np
from typing import Dict
from ase import Atoms
from ase.neighborlist import neighbor_list


def get_pcvector(
    atoms: Atoms,
    cutoff: float = 5.0,
    device: torch.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    dtype: torch.dtype = torch.double,
):
    i, j, D = neighbor_list("ijD", atoms, cutoff)
    side_array = torch.from_numpy(
        np.vstack([np.array(i), np.array(j)]).reshape(2, -1).transpose(1, 0)
    ).to(device)
    side_vector = torch.from_numpy(np.array(D)).to(device).to(dtype)
    return side_vector, side_array

class WindowArray(torch.nn.Module):
    def __init__(self,length,dim,device,dtype):
        super().__init__()
        self.register_buffer(
            "data", torch.zeros(size=(length,dim),dtype=dtype,device=device)
        )
        self.count = 0
        self.device = device
        self.dtype = dtype
        self.length = length
        self.idx = 0
        self.loops = 0
    
    def add_a_data(self,a_data:torch.Tensor):
        self.data[self.idx]=a_data
        self.count+=1
        self.loops=self.count//self.length
        self.idx = self.count%self.length

    def get_arrays(self):
        new = torch.cat([self.data[self.idx:,:],self.data[:self.idx,:]],dim=0)
        old = self.data[:self.idx,:]
        if self.loops>0:
            return new
        else:
            return old
        

class MonotoneInterp1D(torch.nn.Module):
    def __init__(self, x, y):
        """
        x, y: shape (n,), 单调递增输入
        """
        super().__init__()
        self.register_buffer("x", x.detach().clone().contiguous())
        self.register_buffer("y", y.detach().clone().contiguous())
        self.device = self.x.device

        n = len(x)
        h = x[1:] - x[:-1]
        delta = (y[1:] - y[:-1]) / h

        # 计算导数 d_i (Fritsch–Carlson)
        d = torch.zeros_like(y)
        d[0], d[-1] = delta[0], delta[-1]
        h1, h2 = h[:-1], h[1:]
        delta1, delta2 = delta[:-1], delta[1:]
        mask = delta1 * delta2 > 0
        w1 = 2 * h2 + h1
        w2 = h2 + 2 * h1
        d[1:-1] = torch.where(
            mask,
            (w1 + w2) / (w1 / delta1 + w2 / delta2),
            torch.zeros_like(delta1)
        )

        # 保存区间系数（每段四个系数）
        # 多项式: y = c0 + c1*t + c2*t^2 + c3*t^3
        c0, c1, c2, c3 = [], [], [], []
        for i in range(n - 1):
            dx = h[i]
            dy = y[i+1] - y[i]
            di, di1 = d[i], d[i+1]
            c0.append(y[i])
            c1.append(di * dx)
            c2.append(3*dy - dx*(2*di + di1))
            c3.append(-2*dy + dx*(di + di1))
        self.register_buffer("x0", x[:-1].detach().clone())
        self.register_buffer("h", h.detach().clone())
        self.register_buffer("c0", torch.stack(c0))
        self.register_buffer("c1", torch.stack(c1))
        self.register_buffer("c2", torch.stack(c2))
        self.register_buffer("c3", torch.stack(c3))
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            x = dicts["MonotoneInterp"]["x"].to(dicts["Settings"]["device"]).to(dicts["Settings"]["dtype"]),
            y = dicts["MonotoneInterp"]["y"].to(dicts["Settings"]["device"]).to(dicts["Settings"]["dtype"])
            )
    @torch.no_grad()
    def __call__(self, xq):
        idx = torch.searchsorted(self.x, xq) - 1
        idx = idx.clamp(0, len(self.h) - 1)
        dx = (xq - self.x0[idx]) / self.h[idx]
        # Horner形式计算三次多项式
        yq = self.c0[idx] + dx * (self.c1[idx] + dx * (self.c2[idx] + dx * self.c3[idx]))
        return yq
    
def kmeans_torch(X, k=3, n_iters=50):
    N, D = X.shape
    indices = torch.randperm(N)[:k]
    centers = X[indices].clone()

    for _ in range(n_iters):
        # (N, K)
        dist = torch.cdist(X, centers)

        labels = dist.argmin(dim=1)

        new_centers = []
        for i in range(k):
            mask = labels == i
            if mask.sum() > 0:
                new_centers.append(X[mask].mean(dim=0))
            else:
                new_centers.append(centers[i])
        centers = torch.stack(new_centers, dim=0)

    return centers, labels

def pca_torch(X, n_components=2, center=True, return_model=False):
    X = X.float()

    if center:
        mean = X.mean(dim=0, keepdim=True)
        X_centered = X - mean
    else:
        mean = torch.zeros_like(X[:1])
        X_centered = X

    U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)

    components = Vh[:n_components]  # (k, D)

    X_proj = X_centered @ components.T  # (N, k)

    if return_model:
        return X_proj, mean, components
    else:
        return X_proj
    


def kmeanspp_init(X, k):
    N, D = X.shape
    device = X.device

    centers = []
    first_idx = torch.randint(0, N, (1,), device=device).item()
    centers.append(X[first_idx])

    for _ in range(1, k):
        current_centers = torch.stack(centers, dim=0)   # (m, D)
        dist = torch.cdist(X, current_centers)          # (N, m)
        min_dist2 = dist.min(dim=1).values ** 2         # (N,)

        probs = min_dist2 / (min_dist2.sum() + 1e-12)
        next_idx = torch.multinomial(probs, 1).item()
        centers.append(X[next_idx])

    return torch.stack(centers, dim=0)
    
def kmeans_single(X, k=3, n_iters=100, tol=1e-6, init_centers=None):
    X = X.float()
    N, D = X.shape

    if init_centers is None:
        centers = kmeanspp_init(X, k)
    else:
        centers = init_centers.clone()

    for _ in range(n_iters):
        old_centers = centers.clone()

        dist = torch.cdist(X, centers)      # (N, k)
        labels = dist.argmin(dim=1)         # (N,)

        new_centers = []
        for i in range(k):
            mask = (labels == i)
            if mask.any():
                new_centers.append(X[mask].mean(dim=0))
            else:
                new_centers.append(centers[i])

        centers = torch.stack(new_centers, dim=0)

        shift = torch.norm(centers - old_centers, dim=1).max()
        if shift < tol:
            break

    inertia = ((X - centers[labels]) ** 2).sum()
    return centers, labels, inertia
