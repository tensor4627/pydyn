from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from pydyn.sampling.base.bias import FFWTPDMetaDGaussianBias, WTMetaDGaussianBias


ArrayLike = Union[Sequence[float], np.ndarray, torch.Tensor]


@dataclass
class WTMetaDRBiasResult:
    """Per-hill PLUMED-style reweighting quantities."""

    cv_traj: np.ndarray
    bias: np.ndarray
    rct: np.ndarray
    rbias: np.ndarray
    logweight: np.ndarray
    grid_min: np.ndarray
    grid_max: np.ndarray
    grid_bins: np.ndarray

    def save(self, path: Union[str, Path], fmt: str = "%.10e") -> None:
        dim = self.cv_traj.shape[1]
        fields = ["bias", "rct", "rbias", "logweight"]
        fields.extend(f"cv{i}" for i in range(dim))
        header = "#! FIELDS " + " ".join(fields)
        data = np.column_stack((self.bias, self.rct, self.rbias, self.logweight, self.cv_traj))
        np.savetxt(path, data, fmt=fmt, header=header, comments="")


@dataclass
class WTMetaDFESResult:
    """Weighted histogram free-energy surface."""

    centers: Tuple[np.ndarray, ...]
    edges: Tuple[np.ndarray, ...]
    free_energy: np.ndarray
    probability: np.ndarray
    histogram: np.ndarray
    cv_indices: Tuple[int, ...]

    def save(self, path: Union[str, Path], fmt: str = "%.10e") -> None:
        mesh = np.meshgrid(*self.centers, indexing="ij")
        coords = [axis.reshape(-1) for axis in mesh]
        data = np.column_stack(
            coords
            + [
                self.free_energy.reshape(-1),
                self.probability.reshape(-1),
                self.histogram.reshape(-1),
            ]
        )
        fields = [f"cv{i}" for i in self.cv_indices] + ["free_energy", "probability", "histogram"]
        header = "#! FIELDS " + " ".join(fields)
        np.savetxt(path, data, fmt=fmt, header=header, comments="")


@dataclass
class WTMetaDSumHillsResult:
    """Direct sum_hills-style reconstruction on a CV grid."""

    centers: Tuple[np.ndarray, ...]
    edges: Tuple[np.ndarray, ...]
    free_energy: np.ndarray
    bias: np.ndarray
    grid_min: np.ndarray
    grid_max: np.ndarray
    grid_bins: np.ndarray

    def save(self, path: Union[str, Path], fmt: str = "%.10e") -> None:
        mesh = np.meshgrid(*self.centers, indexing="ij")
        coords = [axis.reshape(-1) for axis in mesh]
        data = np.column_stack(coords + [self.free_energy.reshape(-1), self.bias.reshape(-1)])
        fields = [f"cv{i}" for i in range(len(self.centers))] + ["free_energy", "bias"]
        header = "#! FIELDS " + " ".join(fields)
        np.savetxt(path, data, fmt=fmt, header=header, comments="")


@dataclass
class WTMetaDBenchmarkResult:
    """Timing and overlap metrics for direct and reweighted WTMetaD reconstructions."""

    n_hills: int
    grid_bins: np.ndarray
    sum_hills_time: float
    reweighting_time: float
    overlap_points: int
    overlap_rmse: float
    overlap_mae: float
    sum_hills: WTMetaDSumHillsResult
    rbias: WTMetaDRBiasResult
    reweighting: WTMetaDFESResult


class WTMetaDReweighting:
    """Reconstruct PLUMED REWEIGHT_METAD-style rbias and FES for GAS hills files.

    ``GASGaussian.txt`` is expected to contain one deposited hill per row:
    column 0 is the instantaneous WTMetaD bias at the hill center and the
    following columns are the CVs.  The first column is used both to recover
    the well-tempered hill heights and, by default, as the node bias in
    ``rbias = bias - rct``.
    """

    kb = 8.617343e-5  # eV/K, kept consistent with base.bias

    def __init__(
        self,
        bias: WTMetaDGaussianBias,
        gaussian_path: Optional[Union[str, Path]] = None,
        gaussians: Optional[ArrayLike] = None,
        dim: Optional[int] = None,
        grid_min: Optional[ArrayLike] = None,
        grid_max: Optional[ArrayLike] = None,
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        include_current_hill: bool = False,
        rct_stride: int = 1,
        node_bias_source: str = "file",
        max_grid_points: int = 2_000_000,
        grid_chunk_size: int = 262_144,
    ):
        self.bias = bias
        self.gaussian_path = Path(gaussian_path) if gaussian_path is not None else None
        self.include_current_hill = include_current_hill
        self.rct_stride = int(rct_stride)
        self.node_bias_source = node_bias_source
        self.max_grid_points = int(max_grid_points)
        self.grid_chunk_size = int(grid_chunk_size)

        if self.rct_stride < 1:
            raise ValueError("rct_stride must be >= 1.")
        if self.node_bias_source not in {"file", "reconstructed"}:
            raise ValueError("node_bias_source must be 'file' or 'reconstructed'.")

        self.device = self.bias.sigma.device
        self.dtype = self.bias.sigma.dtype
        self.gamma = float(self.bias.bias_factor)
        self.temper = float(self.bias.temper)
        if self.gamma <= 1.0:
            raise ValueError("WTMetaD reweighting requires bias_factor > 1.")
        if self.temper <= 0.0:
            raise ValueError("Temperature must be positive.")

        self.dim = int(dim) if dim is not None else int(self.bias.sigma.reshape(-1).numel())
        self._configured_grid_min = self._optional_numpy_vector(grid_min, self.dim)
        self._configured_grid_max = self._optional_numpy_vector(grid_max, self.dim)
        self._configured_grid_bins = self._optional_bins(grid_bins, self.dim)

        self.gaussians: Optional[np.ndarray] = None
        self.bias_traj: Optional[np.ndarray] = None
        self.cv_traj: Optional[np.ndarray] = None
        self.rbias_result: Optional[WTMetaDRBiasResult] = None
        if gaussians is not None:
            self.set_gaussians(gaussians)
        elif self.gaussian_path is not None:
            self.load_gaussians(self.gaussian_path)

    @classmethod
    def from_parameters(
        cls,
        sigma: ArrayLike,
        weight: ArrayLike,
        scale: Optional[ArrayLike],
        temp: float,
        bias_factor: float,
        gaussian_path: Optional[Union[str, Path]] = None,
        gaussians: Optional[ArrayLike] = None,
        cv_wrap: Optional[ArrayLike] = None,
        clamp_factor: float = 5.0,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.double,
        **kwargs,
    ) -> "WTMetaDReweighting":
        sigma_t = cls._to_tensor(sigma, device=device, dtype=dtype)
        weight_t = cls._to_tensor(weight, device=device, dtype=dtype)
        if scale is None:
            scale_t = torch.ones_like(sigma_t).reshape(-1)
        else:
            scale_t = cls._to_tensor(scale, device=device, dtype=dtype)
        if cv_wrap is None:
            bias = WTMetaDGaussianBias(
                sigma=sigma_t,
                weight=weight_t,
                scale=scale_t,
                temp=temp,
                bias_factor=bias_factor,
                clamp_factor=clamp_factor,
            )
        else:
            bias = FFWTPDMetaDGaussianBias(
                sigma=sigma_t,
                weight=weight_t,
                scale=scale_t,
                temp=temp,
                pdl=cls._to_tensor(cv_wrap, device=device, dtype=dtype),
                bias_factor=bias_factor,
                clamp_factor=clamp_factor,
            )
        return cls(bias=bias, gaussian_path=gaussian_path, gaussians=gaussians, **kwargs)

    @classmethod
    def from_pt(
        cls,
        pt_path: Union[str, Path],
        gaussian_path: Optional[Union[str, Path]] = None,
        gaussians: Optional[ArrayLike] = None,
        bias_name: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ) -> "WTMetaDReweighting":
        module = torch.jit.load(str(pt_path), map_location=device)
        source_name, source = cls._find_gaussian_module(
            module,
            bias_name=bias_name,
            require_wt_params=True,
        )
        extracted_dtype = dtype if dtype is not None else source.sigma.dtype
        sigma = source.sigma.detach().to(device=device, dtype=extracted_dtype).reshape(-1)
        weight = source.weight.detach().to(device=device, dtype=extracted_dtype).reshape(-1)
        scale = source.scale.detach().to(device=device, dtype=extracted_dtype).reshape(-1)
        bias_factor = cls._read_scalar_attr(source, ("bias_factor", "gamma"))
        temp = cls._read_scalar_attr(source, ("temper", "temp", "temperature", "T"))
        if bias_factor is None or temp is None:
            raise ValueError(
                "The pt bias module provides sigma/weight/scale but not WTMetaD temp/bias_factor. "
                "Only newer WTMetaDGaussianBias and FFWTPDMetaDGaussianBias pt files are supported by from_pt()."
            )
        bias_factor = float(bias_factor)
        temp = float(temp)

        cv_wrap = None
        if hasattr(source, "pdl"):
            pdl = source.pdl.detach().to(device=device, dtype=extracted_dtype)
            if pdl.numel() == sigma.numel() * 2:
                cv_wrap = pdl.reshape(-1, 2)

        obj = cls.from_parameters(
            sigma=sigma,
            weight=weight,
            scale=scale,
            temp=temp,
            bias_factor=bias_factor,
            gaussian_path=gaussian_path,
            gaussians=gaussians,
            cv_wrap=cv_wrap,
            device=device,
            dtype=extracted_dtype,
            **kwargs,
        )
        obj.pt_path = Path(pt_path)
        obj.pt_bias_name = source_name
        return obj

    @classmethod
    def from_artifact(
        cls,
        artifact_path: Union[str, Path],
        gaussian_path: Optional[Union[str, Path]] = None,
        gaussians: Optional[ArrayLike] = None,
        bias_name: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ) -> "WTMetaDReweighting":
        """Load WTMetaD parameters from TorchScript or bundle metadata."""
        source = Path(artifact_path)
        if source.suffix == ".pt" and not source.name.endswith(".manifest.pt"):
            return cls.from_pt(
                source,
                gaussian_path=gaussian_path,
                gaussians=gaussians,
                bias_name=bias_name,
                device=device,
                dtype=dtype,
                **kwargs,
            )

        from pydyn.sampling.base.artifact import load_manifest

        manifest = load_manifest(source)
        if manifest.get("route") != "bias":
            raise ValueError("WTMetaD reweighting requires a bias-route artifact")
        candidates = manifest.get("scientific", {}).get("wtmetad_biases", [])
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Artifact metadata contains no WTMetaD bias parameters")
        if bias_name is not None:
            matches = [item for item in candidates if item.get("name") == bias_name]
            if not matches:
                raise ValueError(f"No WTMetaD bias metadata named {bias_name!r}")
            selected = matches[0]
        elif len(candidates) == 1:
            selected = candidates[0]
        else:
            default_name = manifest.get("scientific", {}).get("default_wtmetad_bias")
            matches = [item for item in candidates if item.get("name") == default_name]
            if len(matches) != 1:
                names = ", ".join(str(item.get("name", "<unnamed>")) for item in candidates)
                raise ValueError(
                    f"Multiple WTMetaD biases are present: {names}. Pass bias_name."
                )
            selected = matches[0]

        if dtype is None:
            dtype_name = str(manifest["abi"]["inputs"][0]["dtype"])
            dtype = getattr(torch, dtype_name, None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"Unsupported artifact dtype {dtype_name!r}")
        obj = cls.from_parameters(
            sigma=selected["sigma"],
            weight=selected["weight"],
            scale=selected.get("scale"),
            temp=float(selected["temperature"]),
            bias_factor=float(selected["bias_factor"]),
            gaussian_path=gaussian_path,
            gaussians=gaussians,
            cv_wrap=selected.get("cv_wrap"),
            device=device,
            dtype=dtype,
            **kwargs,
        )
        obj.artifact_path = source
        obj.pt_bias_name = str(selected.get("name", ""))
        return obj

    @classmethod
    def _find_gaussian_module(
        cls,
        module: torch.nn.Module,
        bias_name: Optional[str],
        require_wt_params: bool,
    ):
        gaussian_matches = []
        wt_matches = []
        for name, submodule in module.named_modules():
            gaussian_required = ("sigma", "weight", "scale")
            if not all(hasattr(submodule, attr) for attr in gaussian_required):
                continue
            gaussian_matches.append((name, submodule))
            has_bias_factor = cls._read_scalar_attr(submodule, ("bias_factor", "gamma")) is not None
            has_temp = cls._read_scalar_attr(submodule, ("temper", "temp", "temperature", "T")) is not None
            if has_bias_factor and has_temp:
                wt_matches.append((name, submodule))

        if bias_name is not None:
            for name, submodule in gaussian_matches:
                if name == bias_name:
                    if require_wt_params:
                        has_bias_factor = cls._read_scalar_attr(submodule, ("bias_factor", "gamma")) is not None
                        has_temp = cls._read_scalar_attr(submodule, ("temper", "temp", "temperature", "T")) is not None
                        if not (has_bias_factor and has_temp):
                            raise ValueError(
                                f"Bias module {bias_name!r} has sigma/weight/scale but not WTMetaD temp/bias_factor. "
                                "Only newer WTMetaDGaussianBias and FFWTPDMetaDGaussianBias pt files are supported."
                            )
                    return name, submodule
            raise ValueError(f"No Gaussian-bias-like submodule named {bias_name!r} found.")

        matches = wt_matches if require_wt_params else gaussian_matches
        if not matches:
            if gaussian_matches:
                names = ", ".join(name or "<root>" for name, _ in gaussian_matches)
                raise ValueError(
                    f"Found Gaussian bias modules without WTMetaD temp/bias_factor: {names}. "
                    "Only newer WTMetaDGaussianBias and FFWTPDMetaDGaussianBias pt files are supported."
                )
            raise ValueError("No Gaussian-bias-like submodule found in the pt file.")
        if len(matches) > 1:
            names = ", ".join(name or "<root>" for name, _ in matches)
            raise ValueError(f"Multiple Gaussian-bias-like submodules found: {names}. Pass bias_name.")
        return matches[0]

    @staticmethod
    def _read_scalar_attr(module: torch.nn.Module, names: Sequence[str]) -> Optional[float]:
        for name in names:
            if not hasattr(module, name):
                continue
            value = getattr(module, name)
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                return float(value.detach().cpu().reshape(()))
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _to_tensor(value: ArrayLike, device: Union[str, torch.device], dtype: torch.dtype) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().clone().to(device=device, dtype=dtype)
        return torch.as_tensor(value, device=device, dtype=dtype)

    @staticmethod
    def _optional_numpy_vector(value: Optional[ArrayLike], dim: int) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size != dim:
            raise ValueError(f"Expected {dim} grid values, got {arr.size}.")
        return arr

    @staticmethod
    def _optional_bins(value: Optional[Union[int, Sequence[int], np.ndarray]], dim: int) -> Optional[np.ndarray]:
        if value is None:
            return None
        if np.isscalar(value):
            bins = np.full(dim, int(value), dtype=int)
        else:
            bins = np.asarray(value, dtype=int).reshape(-1)
        if bins.size != dim:
            raise ValueError(f"Expected {dim} grid bin counts, got {bins.size}.")
        if np.any(bins < 1):
            raise ValueError("grid_bins must be positive.")
        return bins

    def load_gaussians(self, path: Union[str, Path]) -> None:
        data = np.loadtxt(path)
        self.set_gaussians(data)
        self.gaussian_path = Path(path)

    def set_gaussians(self, gaussians: ArrayLike) -> None:
        data = np.asarray(gaussians, dtype=float)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.ndim != 2 or data.shape[1] < self.dim + 1:
            raise ValueError(
                f"Gaussian data must have at least {self.dim + 1} columns: bias plus {self.dim} CV columns."
            )
        self.gaussians = data[:, : self.dim + 1].copy()
        self.bias_traj = self.gaussians[:, 0].copy()
        self.cv_traj = self.gaussians[:, 1 : self.dim + 1].copy()
        self.rbias_result = None

    def compute_rbias(
        self,
        grid_min: Optional[ArrayLike] = None,
        grid_max: Optional[ArrayLike] = None,
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]] = None,
    ) -> WTMetaDRBiasResult:
        if self.bias_traj is None or self.cv_traj is None:
            raise ValueError("No Gaussian data loaded. Pass gaussian_path or gaussians first.")

        grid_min_np, grid_max_np, grid_bins_np = self._resolve_grid(grid_min, grid_max, grid_bins)
        grid_points, _ = self._make_grid(grid_min_np, grid_max_np, grid_bins_np)
        if grid_points.shape[0] > self.max_grid_points:
            raise ValueError(
                f"RCT grid has {grid_points.shape[0]} points, above max_grid_points={self.max_grid_points}."
            )

        cv_t = torch.as_tensor(self.cv_traj, device=self.device, dtype=self.dtype)
        bias_t = torch.as_tensor(self.bias_traj, device=self.device, dtype=self.dtype).reshape(-1)
        heights = self._hill_heights(bias_t)
        grid_t = torch.as_tensor(grid_points, device=self.device, dtype=self.dtype)

        n_hills = cv_t.shape[0]
        bias_grid = torch.zeros(grid_t.shape[0], device=self.device, dtype=self.dtype)
        rct_values = torch.empty(n_hills, device=self.device, dtype=self.dtype)
        node_bias_values = torch.empty(n_hills, device=self.device, dtype=self.dtype)
        current_rct = torch.zeros((), device=self.device, dtype=self.dtype)

        for i in range(n_hills):
            if self.include_current_hill:
                self._add_hill_to_grid(bias_grid, grid_t, cv_t[i], heights[i])

            if i % self.rct_stride == 0:
                current_rct = self._calculate_rct(bias_grid)
            rct_values[i] = current_rct
            node_bias_values[i] = self._node_bias(i, cv_t, bias_t, heights)

            if not self.include_current_hill:
                self._add_hill_to_grid(bias_grid, grid_t, cv_t[i], heights[i])

        rbias = node_bias_values - rct_values
        beta = 1.0 / (self.kb * self.temper)
        logweight = beta * rbias

        result = WTMetaDRBiasResult(
            cv_traj=self.cv_traj.copy(),
            bias=node_bias_values.detach().cpu().numpy(),
            rct=rct_values.detach().cpu().numpy(),
            rbias=rbias.detach().cpu().numpy(),
            logweight=logweight.detach().cpu().numpy(),
            grid_min=grid_min_np.copy(),
            grid_max=grid_max_np.copy(),
            grid_bins=grid_bins_np.copy(),
        )
        self.rbias_result = result
        return result

    def sum_hills_free_energy(
        self,
        grid_min: Optional[ArrayLike] = None,
        grid_max: Optional[ArrayLike] = None,
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        shift_min: bool = True,
    ) -> WTMetaDSumHillsResult:
        if self.bias_traj is None or self.cv_traj is None:
            raise ValueError("No Gaussian data loaded. Pass gaussian_path or gaussians first.")

        grid_min_np, grid_max_np, grid_bins_np = self._resolve_grid(grid_min, grid_max, grid_bins)
        grid_points, centers = self._make_grid(grid_min_np, grid_max_np, grid_bins_np)
        if grid_points.shape[0] > self.max_grid_points:
            raise ValueError(
                f"sum_hills grid has {grid_points.shape[0]} points, above max_grid_points={self.max_grid_points}."
            )

        cv_t = torch.as_tensor(self.cv_traj, device=self.device, dtype=self.dtype)
        bias_t = torch.as_tensor(self.bias_traj, device=self.device, dtype=self.dtype).reshape(-1)
        heights = self._hill_heights(bias_t)
        grid_t = torch.as_tensor(grid_points, device=self.device, dtype=self.dtype)

        bias_grid = self._bias_from_hills(grid_t, cv_t, heights)
        bias_np = bias_grid.detach().cpu().numpy().reshape(tuple(grid_bins_np.tolist()))
        fes = -(self.gamma / (self.gamma - 1.0)) * bias_np
        if shift_min:
            fes = fes - np.nanmin(fes)

        edges = tuple(np.linspace(grid_min_np[i], grid_max_np[i], grid_bins_np[i] + 1) for i in range(self.dim))
        return WTMetaDSumHillsResult(
            centers=centers,
            edges=edges,
            free_energy=fes,
            bias=bias_np,
            grid_min=grid_min_np.copy(),
            grid_max=grid_max_np.copy(),
            grid_bins=grid_bins_np.copy(),
        )

    def free_energy_surface(
        self,
        rbias_result: Optional[WTMetaDRBiasResult] = None,
        cv_indices: Optional[Iterable[int]] = None,
        grid_min: Optional[ArrayLike] = None,
        grid_max: Optional[ArrayLike] = None,
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        shift_min: bool = True,
    ) -> WTMetaDFESResult:
        result = rbias_result if rbias_result is not None else self.rbias_result
        if result is None:
            result = self.compute_rbias()

        if cv_indices is None:
            indices = tuple(range(result.cv_traj.shape[1]))
        else:
            indices = tuple(int(i) for i in cv_indices)
        if not indices:
            raise ValueError("cv_indices cannot be empty.")
        if min(indices) < 0 or max(indices) >= result.cv_traj.shape[1]:
            raise ValueError("cv_indices contains an out-of-range dimension.")

        samples = result.cv_traj[:, indices]
        dim = len(indices)
        min_np, max_np, bins_np = self._resolve_grid_for_samples(
            samples=samples,
            grid_min=grid_min,
            grid_max=grid_max,
            grid_bins=grid_bins,
            fallback_min=result.grid_min[list(indices)],
            fallback_max=result.grid_max[list(indices)],
            fallback_bins=result.grid_bins[list(indices)],
        )
        edges = tuple(np.linspace(min_np[i], max_np[i], bins_np[i] + 1) for i in range(dim))
        centers = tuple(0.5 * (edge[:-1] + edge[1:]) for edge in edges)

        scaled_logweight = result.logweight - np.max(result.logweight)
        weights = np.exp(scaled_logweight)
        hist, _ = np.histogramdd(samples, bins=edges, weights=weights)
        bin_volume = float(np.prod([(edge[1] - edge[0]) for edge in edges]))
        total = float(np.sum(hist))
        probability = np.zeros_like(hist, dtype=float)
        if total > 0.0 and bin_volume > 0.0:
            probability = hist / (total * bin_volume)

        fes = np.full_like(probability, np.inf, dtype=float)
        positive = probability > 0.0
        fes[positive] = -self.kb * self.temper * np.log(probability[positive])
        if shift_min and np.any(positive):
            fes[positive] -= np.nanmin(fes[positive])

        return WTMetaDFESResult(
            centers=centers,
            edges=edges,
            free_energy=fes,
            probability=probability,
            histogram=hist,
            cv_indices=indices,
        )

    def run(
        self,
        rbias_path: Optional[Union[str, Path]] = None,
        fes_path: Optional[Union[str, Path]] = None,
        cv_indices: Optional[Iterable[int]] = None,
    ) -> Tuple[WTMetaDRBiasResult, WTMetaDFESResult]:
        rbias = self.compute_rbias()
        fes = self.free_energy_surface(rbias_result=rbias, cv_indices=cv_indices)
        if rbias_path is not None:
            rbias.save(rbias_path)
        if fes_path is not None:
            fes.save(fes_path)
        return rbias, fes

    def benchmark_reconstruction(
        self,
        grid_min: Optional[ArrayLike] = None,
        grid_max: Optional[ArrayLike] = None,
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        max_hills: Optional[int] = None,
        rct_stride: Optional[int] = None,
    ) -> WTMetaDBenchmarkResult:
        if self.gaussians is None:
            raise ValueError("No Gaussian data loaded. Pass gaussian_path or gaussians first.")

        old_gaussians = self.gaussians
        old_bias_traj = self.bias_traj
        old_cv_traj = self.cv_traj
        old_rbias_result = self.rbias_result
        old_rct_stride = self.rct_stride

        if max_hills is not None:
            max_hills = int(max_hills)
            if max_hills < 1:
                raise ValueError("max_hills must be positive.")
            self.set_gaussians(old_gaussians[:max_hills])
        if rct_stride is not None:
            rct_stride = int(rct_stride)
            if rct_stride < 1:
                raise ValueError("rct_stride must be >= 1.")
            self.rct_stride = rct_stride

        try:
            start = time.perf_counter()
            sum_hills = self.sum_hills_free_energy(
                grid_min=grid_min,
                grid_max=grid_max,
                grid_bins=grid_bins,
            )
            sum_hills_time = time.perf_counter() - start

            start = time.perf_counter()
            rbias = self.compute_rbias(
                grid_min=grid_min,
                grid_max=grid_max,
                grid_bins=grid_bins,
            )
            reweighting = self.free_energy_surface(
                rbias_result=rbias,
                grid_min=grid_min,
                grid_max=grid_max,
                grid_bins=grid_bins,
            )
            reweighting_time = time.perf_counter() - start

            overlap_points, overlap_rmse, overlap_mae = self._fes_overlap_metrics(
                sum_hills.free_energy,
                reweighting.free_energy,
            )

            return WTMetaDBenchmarkResult(
                n_hills=int(self.gaussians.shape[0]),
                grid_bins=sum_hills.grid_bins.copy(),
                sum_hills_time=sum_hills_time,
                reweighting_time=reweighting_time,
                overlap_points=overlap_points,
                overlap_rmse=overlap_rmse,
                overlap_mae=overlap_mae,
                sum_hills=sum_hills,
                rbias=rbias,
                reweighting=reweighting,
            )
        finally:
            self.gaussians = old_gaussians
            self.bias_traj = old_bias_traj
            self.cv_traj = old_cv_traj
            self.rbias_result = old_rbias_result
            self.rct_stride = old_rct_stride

    def _resolve_grid(
        self,
        grid_min: Optional[ArrayLike],
        grid_max: Optional[ArrayLike],
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.cv_traj is None:
            raise ValueError("No Gaussian data loaded.")
        min_np = self._optional_numpy_vector(grid_min, self.dim)
        max_np = self._optional_numpy_vector(grid_max, self.dim)
        bins_np = self._optional_bins(grid_bins, self.dim)
        if min_np is None:
            min_np = self._configured_grid_min
        if max_np is None:
            max_np = self._configured_grid_max
        if bins_np is None:
            bins_np = self._configured_grid_bins

        inferred_min, inferred_max = self._infer_grid_bounds(self.cv_traj)
        if min_np is None:
            min_np = inferred_min
        if max_np is None:
            max_np = inferred_max
        if bins_np is None:
            bins_np = self._default_bins(self.dim)
        if np.any(max_np <= min_np):
            raise ValueError("Each grid_max value must be larger than grid_min.")
        return min_np.astype(float), max_np.astype(float), bins_np.astype(int)

    def _resolve_grid_for_samples(
        self,
        samples: np.ndarray,
        grid_min: Optional[ArrayLike],
        grid_max: Optional[ArrayLike],
        grid_bins: Optional[Union[int, Sequence[int], np.ndarray]],
        fallback_min: np.ndarray,
        fallback_max: np.ndarray,
        fallback_bins: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dim = samples.shape[1]
        min_np = self._optional_numpy_vector(grid_min, dim)
        max_np = self._optional_numpy_vector(grid_max, dim)
        bins_np = self._optional_bins(grid_bins, dim)
        inferred_min, inferred_max = self._infer_grid_bounds(samples)
        if min_np is None:
            min_np = fallback_min if fallback_min.size == dim else inferred_min
        if max_np is None:
            max_np = fallback_max if fallback_max.size == dim else inferred_max
        if bins_np is None:
            bins_np = fallback_bins if fallback_bins.size == dim else self._default_bins(dim)
        if np.any(max_np <= min_np):
            raise ValueError("Each grid_max value must be larger than grid_min.")
        return min_np.astype(float), max_np.astype(float), bins_np.astype(int)

    def _infer_grid_bounds(self, samples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sample_min = np.nanmin(samples, axis=0)
        sample_max = np.nanmax(samples, axis=0)
        span = sample_max - sample_min
        sigma = self.bias.sigma.detach().cpu().numpy().reshape(-1)[: samples.shape[1]]
        if sigma.size < samples.shape[1]:
            sigma = np.pad(sigma, (0, samples.shape[1] - sigma.size), constant_values=np.nan)
        pad = np.maximum(0.05 * span, 0.5 * np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0))
        pad = np.where(pad > 0.0, pad, 0.5)
        return sample_min - pad, sample_max + pad

    @staticmethod
    def _default_bins(dim: int) -> np.ndarray:
        if dim == 1:
            return np.array([200], dtype=int)
        if dim == 2:
            return np.array([100, 100], dtype=int)
        return np.full(dim, 40, dtype=int)

    @staticmethod
    def _make_grid(
        grid_min: np.ndarray, grid_max: np.ndarray, grid_bins: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        axes = tuple(
            np.linspace(grid_min[i], grid_max[i], grid_bins[i] + 1, dtype=float) for i in range(grid_bins.size)
        )
        centers = tuple(0.5 * (axis[:-1] + axis[1:]) for axis in axes)
        mesh = np.meshgrid(*centers, indexing="ij")
        points = np.stack([axis.reshape(-1) for axis in mesh], axis=1)
        return points, centers

    def _hill_heights(self, bias_t: torch.Tensor) -> torch.Tensor:
        kbt_delta = self.kb * self.temper * (self.gamma - 1.0)
        factor = torch.exp(-bias_t / kbt_delta)
        weight = self.bias.weight.reshape(-1).to(device=self.device, dtype=self.dtype)
        if weight.numel() == 1:
            return weight[0] * factor
        if weight.numel() == bias_t.numel():
            return weight * factor
        raise ValueError("WTMetaDGaussianBias.weight must be scalar or match the number of hills.")

    def _node_bias(
        self,
        idx: int,
        cv_t: torch.Tensor,
        bias_t: torch.Tensor,
        heights: torch.Tensor,
    ) -> torch.Tensor:
        if self.node_bias_source == "file":
            value = bias_t[idx]
            if self.include_current_hill:
                value = value + heights[idx]
            return value

        end = idx + 1 if self.include_current_hill else idx
        if end <= 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        point = cv_t[idx].reshape(1, -1)
        return self._bias_from_hills(point, cv_t[:end], heights[:end]).reshape(())

    def _calculate_rct(self, bias_grid: torch.Tensor) -> torch.Tensor:
        beta = 1.0 / (self.kb * self.temper)
        wt_den = self.gamma - 1.0
        log_num = torch.logsumexp((beta * self.gamma / wt_den) * bias_grid, dim=0)
        log_den = torch.logsumexp((beta / wt_den) * bias_grid, dim=0)
        return (1.0 / beta) * (log_num - log_den)

    def _add_hill_to_grid(
        self,
        bias_grid: torch.Tensor,
        grid_t: torch.Tensor,
        center: torch.Tensor,
        height: torch.Tensor,
    ) -> None:
        for start in range(0, grid_t.shape[0], self.grid_chunk_size):
            end = min(start + self.grid_chunk_size, grid_t.shape[0])
            bias_grid[start:end] += height * self._kernel(grid_t[start:end], center)

    def _bias_from_hills(
        self, points: torch.Tensor, centers: torch.Tensor, heights: torch.Tensor
    ) -> torch.Tensor:
        values = torch.zeros(points.shape[0], device=self.device, dtype=self.dtype)
        point_chunk_size = max(1, min(self.grid_chunk_size, 8192))
        hill_chunk_size = max(1, min(self.grid_chunk_size, 2048))
        val_idx = self.bias.valuable_cv_idx.to(device=self.device)
        val_sigma2 = self.bias.val_sigma2.to(device=self.device, dtype=self.dtype)
        for p_start in range(0, points.shape[0], point_chunk_size):
            p_end = min(p_start + point_chunk_size, points.shape[0])
            point_block = points[p_start:p_end]
            block_values = torch.zeros(point_block.shape[0], device=self.device, dtype=self.dtype)
            for h_start in range(0, centers.shape[0], hill_chunk_size):
                h_end = min(h_start + hill_chunk_size, centers.shape[0])
                delta = centers[h_start:h_end].unsqueeze(0) - point_block.unsqueeze(1)
                delta = self._wrap_delta(delta)
                if val_idx.numel() == 0:
                    kernels = torch.ones(delta.shape[:2], device=self.device, dtype=self.dtype)
                else:
                    val_delta = delta[:, :, val_idx]
                    kernels = torch.exp(-torch.sum(val_delta**2 / (2.0 * val_sigma2), dim=2))
                block_values += torch.sum(kernels * heights[h_start:h_end].unsqueeze(0), dim=1)
            values[p_start:p_end] = block_values
        return values

    def _kernel(self, points: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        delta = points - center.reshape(1, -1)
        delta = self._wrap_delta(delta)
        val_idx = self.bias.valuable_cv_idx.to(device=self.device)
        if val_idx.numel() == 0:
            return torch.ones(points.shape[0], device=self.device, dtype=self.dtype)
        val_delta = delta[:, val_idx]
        val_sigma2 = self.bias.val_sigma2.to(device=self.device, dtype=self.dtype)
        return torch.exp(-torch.sum(val_delta**2 / (2.0 * val_sigma2), dim=1))

    def _wrap_delta(self, delta: torch.Tensor) -> torch.Tensor:
        if not all(hasattr(self.bias, attr) for attr in ("s0", "smax")):
            return delta
        s0 = self.bias.s0.to(device=self.device, dtype=self.dtype)
        smax = self.bias.smax.to(device=self.device, dtype=self.dtype)
        while s0.ndim < delta.ndim:
            s0 = s0.unsqueeze(0)
            smax = smax.unsqueeze(0)
        return delta - smax * torch.round((delta - s0) / smax)

    @staticmethod
    def _fes_overlap_metrics(sum_hills_fes: np.ndarray, reweighting_fes: np.ndarray) -> Tuple[int, float, float]:
        mask = np.isfinite(sum_hills_fes) & np.isfinite(reweighting_fes)
        points = int(np.count_nonzero(mask))
        if points == 0:
            return 0, float("nan"), float("nan")
        direct = sum_hills_fes[mask]
        reweighted = reweighting_fes[mask]
        direct = direct - np.min(direct)
        reweighted = reweighted - np.min(reweighted)
        delta = direct - reweighted
        rmse = float(np.sqrt(np.mean(delta**2)))
        mae = float(np.mean(np.abs(delta)))
        return points, rmse, mae


def load_fes_config(path: Union[str, Path]) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("pygas reweight needs PyYAML. Install pyyaml or pygas[full].") from exc

    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("fes.yaml must contain a mapping with grid_min/grid_max/grid_num.")

    grid_min = _read_required_grid_key(cfg, ("grid_min", "min"))
    grid_max = _read_required_grid_key(cfg, ("grid_max", "max"))
    grid_bins = _read_required_grid_key(cfg, ("grid_bins", "grid_bin", "grid_num", "grid_nums", "bins", "bin"))

    grid_min = np.asarray(grid_min, dtype=float).reshape(-1)
    grid_max = np.asarray(grid_max, dtype=float).reshape(-1)
    grid_bins = np.asarray(grid_bins, dtype=int).reshape(-1)
    if grid_min.size != grid_max.size or grid_min.size != grid_bins.size:
        raise ValueError("grid_min, grid_max, and grid_num/grid_bins must have the same length.")
    if np.any(grid_max <= grid_min):
        raise ValueError("Each grid_max value must be larger than grid_min.")
    if np.any(grid_bins < 1):
        raise ValueError("Each grid_num/grid_bins value must be positive.")

    result = {
        "grid_min": grid_min,
        "grid_max": grid_max,
        "grid_bins": grid_bins,
    }
    if "rct_stride" in cfg:
        result["rct_stride"] = int(cfg["rct_stride"])
    if "cv_labels" in cfg:
        result["cv_labels"] = [str(label) for label in cfg["cv_labels"]]
    if "max_free_energy" in cfg:
        result["max_free_energy"] = float(cfg["max_free_energy"])
    return result


def _read_required_grid_key(cfg: dict, names: Sequence[str]):
    for name in names:
        if name in cfg:
            return cfg[name]
    joined = "/".join(names)
    raise ValueError(f"fes.yaml is missing required key: {joined}.")


def save_fes_png(
    fes: WTMetaDFESResult,
    path: Union[str, Path],
    cv_labels: Optional[Sequence[str]] = None,
    max_free_energy: Optional[float] = None,
    dpi: int = 200,
) -> None:
    try:
        import os
        import tempfile

        temp_root = Path(tempfile.gettempdir())
        os.environ.setdefault("MPLCONFIGDIR", str(temp_root / "pygas-matplotlib"))
        os.environ.setdefault("XDG_CACHE_HOME", str(temp_root / "pygas-cache"))
        Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("pygas reweight needs matplotlib to write FES.png. Install matplotlib or pygas[full].") from exc

    dim = len(fes.centers)
    labels = list(cv_labels) if cv_labels is not None else [f"CV {i}" for i in fes.cv_indices]
    if len(labels) < dim:
        labels.extend(f"CV {i}" for i in range(len(labels), dim))

    fig, ax = plt.subplots(figsize=(6.0, 4.8), constrained_layout=True)
    if dim == 1:
        x = fes.centers[0]
        y = fes.free_energy.reshape(-1).copy()
        if max_free_energy is not None:
            y = np.minimum(y, max_free_energy)
        finite = np.isfinite(y)
        if np.any(finite):
            ax.plot(x[finite], y[finite], lw=1.8)
        ax.set_xlabel(labels[0])
        ax.set_ylabel("Free energy")
    else:
        z = fes.free_energy
        if dim > 2:
            index = [slice(None), slice(None)]
            index.extend(size // 2 for size in z.shape[2:])
            z = z[tuple(index)]
        z = z.copy()
        if max_free_energy is not None:
            z = np.minimum(z, max_free_energy)
        x = fes.centers[0]
        y = fes.centers[1]
        xx, yy = np.meshgrid(x, y, indexing="ij")
        mesh = ax.pcolormesh(xx, yy, np.ma.masked_invalid(z), shading="auto")
        fig.colorbar(mesh, ax=ax, label="Free energy")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        if dim > 2:
            ax.set_title("Central slice over remaining CVs")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def run_wtmetad_reweight_from_files(
    pt_path: Union[str, Path],
    gaussian_path: Union[str, Path],
    fes_yaml_path: Union[str, Path],
    rbias_path: Union[str, Path] = "GASrGaussian.txt",
    fes_path: Union[str, Path] = "GASFES.txt",
    png_path: Union[str, Path] = "FES.png",
    device: Union[str, torch.device] = "cpu",
    bias_name: Optional[str] = None,
    rct_stride: Optional[int] = None,
) -> Tuple[WTMetaDRBiasResult, WTMetaDFESResult]:
    cfg = load_fes_config(fes_yaml_path)
    stride = int(rct_stride if rct_stride is not None else cfg.get("rct_stride", 1))

    rw = WTMetaDReweighting.from_artifact(
        artifact_path=pt_path,
        gaussian_path=gaussian_path,
        bias_name=bias_name,
        device=device,
        grid_min=cfg["grid_min"],
        grid_max=cfg["grid_max"],
        grid_bins=cfg["grid_bins"],
        rct_stride=stride,
    )
    rbias = rw.compute_rbias()
    fes = rw.free_energy_surface(
        rbias_result=rbias,
        grid_min=cfg["grid_min"],
        grid_max=cfg["grid_max"],
        grid_bins=cfg["grid_bins"],
    )
    rbias.save(rbias_path)
    fes.save(fes_path)
    save_fes_png(
        fes,
        png_path,
        cv_labels=cfg.get("cv_labels"),
        max_free_energy=cfg.get("max_free_energy"),
    )
    return rbias, fes
