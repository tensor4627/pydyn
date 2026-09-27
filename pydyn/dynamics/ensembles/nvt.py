"""NVT (isothermal) ensemble implementations.
NVT（等温）系综实现。
"""
from .base import Ensemble, MomentumOp, PositionOp, Operator
import cupy as cp
from .nhc import NoseHooverChainThermostatOp
from ...constants import Constants
from ..._validation import _validate_positive_real
from ...forces.properties import POTENTIAL_ENERGY


class BerendsenTemperatureOp(Operator):
    """Berendsen velocity rescaling thermostat.
    Berendsen速度缩放温控器。
    """
    planning_mode = "read_then_write"
    modifies = ("p",)
    _MIN_SCALE = 0.9
    _MAX_SCALE = 1.1

    def __init__(self, t_tau):
        self.t_tau = _validate_positive_real(t_tau, "t_tau")

    def apply(self, state, context, dt):
        if context.target_temp is None:
            raise ValueError("target_temp must be finite and strictly positive")
        target_temp = _validate_positive_real(context.target_temp, "target_temp")
        temperature = context.get_temperature(state)
        if temperature > 0:
            squared_scale = 1 + dt / self.t_tau * (target_temp / temperature - 1)
            # Bound before sqrt: a large cooling step can make this negative.
            scale = cp.sqrt(cp.clip(
                cp.asarray(squared_scale), self._MIN_SCALE**2, self._MAX_SCALE**2
            ))
            state.p *= scale


class NVTBerendsen(Ensemble):
    """NVT ensemble with Berendsen weak coupling thermostat.
    具有Berendsen弱耦合温控器的NVT系综。
    """
    def __init__(self, t_tau, force_evaluator):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (BerendsenTemperatureOp(t_tau), 1.0),
            (MomentumOp(force_evaluator), 0.5),
            (PositionOp(), 1.0),
            (MomentumOp(force_evaluator), 0.5),
        ]


class NVTNoseHoover(Ensemble):
    """NVT ensemble with Nosé-Hoover chain thermostat.
    具有Nosé-Hoover链温控器的NVT系综。
    """
    def __init__(self, t_tau, force_evaluator):
        self.t_tau = t_tau
        self.force_evaluator = force_evaluator
        self.op_list = [
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (MomentumOp(force_evaluator), 0.5),
            (PositionOp(), 1.0),
            (MomentumOp(force_evaluator), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
        ]

    def get_conserved_energy(self, state, context):
        """Calculate conserved quantity for Nosé-Hoover thermostat.
        计算Nosé-Hoover温控器的守恒量。
        """
        kT = Constants.kB * context.target_temp  # eV
        results = self.force_evaluator.compute(
            state, context, properties=[POTENTIAL_ENERGY]
        )
        potential_energy = results[POTENTIAL_ENERGY]
        thermostat = state.get_extension("nh_thermostat", required=True)
        tdof = context.particle_dof(state)
        thermostat_energy = (
            tdof * kT * thermostat.eta[0]
            + kT * cp.sum(thermostat.eta[1:])
            + cp.sum(0.5 * thermostat.p_eta**2 / thermostat.Q)
        )
        conserved_energy = potential_energy + state.kinetic_energy + thermostat_energy
        return float(conserved_energy)


_COMPILER_BERENDSEN = (BerendsenTemperatureOp.apply, BerendsenTemperatureOp.modifies,
    BerendsenTemperatureOp.required_properties, BerendsenTemperatureOp.required_extensions,
    BerendsenTemperatureOp.planning_mode, BerendsenTemperatureOp._MIN_SCALE, BerendsenTemperatureOp._MAX_SCALE)
