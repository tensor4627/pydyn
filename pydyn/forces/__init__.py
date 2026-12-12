"""Force models for molecular dynamics simulations.

This module exposes the force-property routing core eagerly and loads concrete
backend models on demand. Keeping heavyweight backends lazy avoids importing
optional dependencies such as Torch/HOTPP or ASE during lightweight package
imports.

力场模型模块。

该模块会立即导出力场 property 路由核心，并按需加载具体后端模型。
这可以避免轻量级包导入时加载 Torch/HOTPP 或 ASE 等可选依赖。
"""

from importlib import import_module

from .base import ForceModel
from .evaluator import ForceEvaluator, ForceRegistry
from .properties import (
    FORCES,
    VIRIAL,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    MAGNETIC_FORCES,
    MAGNETIC_ENERGY,
    DYNAMIC_PROPERTIES,
    ENERGY_PROPERTIES,
)

_LAZY_EXPORTS = {
    "NEPBatch": ".nep_batch",
    "NEPForceModel": ".nep_force",
    "DPA4CForceModel": ".dpa4c_force",
    "TorchMLForceModel": ".ml",
    "EMTForceModel": ".emt_force",
    "MiaoForceModel": ".hotpp_force",
    "EagerSOCMiaoForceModel": ".hotpp_soc_force",
    "InterfacialDMIForceModel": ".interfacial_dmi_force",
    "OptimizedMiaoForceModel": ".hotpp_force",
    "HeisenbergForceModel": ".heisenberg_force",
    "LandauHeisenbergForceModel": ".landau_heisenberg_force",
    "UFMParameter": ".ufm_force",
    "UFMForceModel": ".ufm_force",
    "LinearCombinationForceModel": ".composite",
}


def __getattr__(name):
    """Load optional force backends only when their public names are requested."""
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NEPBatch",
    "LinearCombinationForceModel",
    "UFMParameter",
    "UFMForceModel",
    "NEPForceModel",
    "ForceModel",
    "ForceEvaluator",
    "ForceRegistry",
    "TorchMLForceModel",
    "DPA4CForceModel",
    "EMTForceModel",
    "MiaoForceModel",
    "EagerSOCMiaoForceModel",
    "InterfacialDMIForceModel",
    "OptimizedMiaoForceModel",
    "HeisenbergForceModel",
    "LandauHeisenbergForceModel",
    "FORCES",
    "VIRIAL",
    "POTENTIAL_ENERGY",
    "SPIN_TORQUES",
    "MAGNETIC_FORCES",
    "MAGNETIC_ENERGY",
    "DYNAMIC_PROPERTIES",
    "ENERGY_PROPERTIES",
]
