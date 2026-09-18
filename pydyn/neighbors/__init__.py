"""Neighbor list calculation modules for efficient force computation.

This package exposes neighbor-list implementations lazily so importing
``pydyn.neighbors`` does not immediately load CUDA extension modules.

邻域列表模块。

该包会按需导出邻域列表实现，避免导入 ``pydyn.neighbors`` 时立即加载
CUDA 扩展模块。
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "SharedNeighborList": ".shared",
    "NeighborRequest": ".shared",
    "CudaNeighborList": ".cuda_neighbor",
    "VerletCudaNeighborList": ".verlet_cuda_neighbor",
    "SmallCellNeighborList": ".small_cell_neighbor",
}


def __getattr__(name):
    """Load neighbor-list implementations only when requested."""
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SharedNeighborList",
    "NeighborRequest",
    "CudaNeighborList",
    "VerletCudaNeighborList",
    "SmallCellNeighborList",
]
