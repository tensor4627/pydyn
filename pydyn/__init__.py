"""PyDyn - GPU-accelerated atomistic simulation.

Dynamics, Monte Carlo, and minimization share state, force evaluation, and
observation tools. Dynamics drivers and integrators live in pydyn.dynamics.

PyDyn - GPU 加速的原子模拟软件包。

动力学、Monte Carlo 和最小化共享状态、力求值与观察器。
动力学驱动器及积分器位于 pydyn.dynamics。
"""

from importlib import import_module

__version__ = "0.1.0"

_LAZY_EXPORTS = {
    # Core classes
    "State": ".state",
    "CanonicalSpinExtension": ".state",
    "TSPINNHThermostatExtension": ".state",
    "SimulationContext": ".context",
    "ResolvedSimulationContext": ".context",
    "TargetStress": ".context",
    "Constant": ".schedules",
    "LinearRamp": ".schedules",
    "PiecewiseConstant": ".schedules",
    "MonteCarlo": ".mc.driver",
    "MonteCarloUpdater": ".mc.updater",
    # Force routing and model classes
    "ForceModel": ".forces.base",
    "NEPForceModel": ".forces.nep_force",
    "TorchMLForceModel": ".forces.ml",
    "DPA4CForceModel": ".forces.dpa4c_force",
    "ForceEvaluator": ".forces.evaluator",
    "ForceRegistry": ".forces.evaluator",
    "FORCES": ".forces.properties",
    "VIRIAL": ".forces.properties",
    "POTENTIAL_ENERGY": ".forces.properties",
    "SPIN_TORQUES": ".forces.properties",
    "MAGNETIC_FORCES": ".forces.properties",
    "MAGNETIC_ENERGY": ".forces.properties",
    "DYNAMIC_PROPERTIES": ".forces.properties",
    "ENERGY_PROPERTIES": ".forces.properties",
    "EMTForceModel": ".forces.emt_force",
    "MiaoForceModel": ".forces.hotpp_force",
    "EagerSOCMiaoForceModel": ".forces.hotpp_soc_force",
    "InterfacialDMIForceModel": ".forces.interfacial_dmi_force",
    "OptimizedMiaoForceModel": ".forces.hotpp_force",
    # Neighbor lists
    "VerletCudaNeighborList": ".neighbors.verlet_cuda_neighbor",
    "LandauHeisenbergForceModel": ".forces.landau_heisenberg_force",
    # Observer classes
    "Observer": ".observers",
    "TableLogger": ".observers",
    "ConsoleLogger": ".observers",
    "HistoryRecorder": ".observers",
    "StateValidator": ".observers",
    "TrajectoryWriter": ".observers",
    "CheckpointWriter": ".observers",
    # Minimization classes
    "DOFAdapter": ".minimize",
    "AtomDOF": ".minimize",
    "CellDOF": ".minimize",
    "SpinDOF": ".minimize",
    "CompositeDOF": ".minimize",
    "FIRE": ".minimize",
    "Minimization": ".minimize",
    "UFMParameter": ".forces.ufm_force",
    "UFMForceModel": ".forces.ufm_force",
    "LinearCombinationForceModel": ".forces.composite",
}


def __getattr__(name):
    """Load public API objects only when they are requested."""
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LinearCombinationForceModel",
    "UFMParameter",
    "UFMForceModel",
    "NEPForceModel",
    "State",
    "CanonicalSpinExtension",
    "TSPINNHThermostatExtension",
    "SimulationContext",
    "ResolvedSimulationContext",
    "TargetStress",
    "Constant",
    "LinearRamp",
    "PiecewiseConstant",
    "MonteCarlo",
    "MonteCarloUpdater",
    "ForceModel",
    "TorchMLForceModel",
    "DPA4CForceModel",
    "ForceEvaluator",
    "ForceRegistry",
    "FORCES",
    "VIRIAL",
    "POTENTIAL_ENERGY",
    "SPIN_TORQUES",
    "MAGNETIC_FORCES",
    "MAGNETIC_ENERGY",
    "DYNAMIC_PROPERTIES",
    "ENERGY_PROPERTIES",
    "EMTForceModel",
    "MiaoForceModel",
    "EagerSOCMiaoForceModel",
    "InterfacialDMIForceModel",
    "OptimizedMiaoForceModel",
    "VerletCudaNeighborList",
    "LandauHeisenbergForceModel",
    "Observer",
    "TableLogger",
    "ConsoleLogger",
    "HistoryRecorder",
    "StateValidator",
    "TrajectoryWriter",
    "CheckpointWriter",
    "DOFAdapter",
    "AtomDOF",
    "CellDOF",
    "SpinDOF",
    "CompositeDOF",
    "FIRE",
    "Minimization",
]
