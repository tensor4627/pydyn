"""Canonical Cartesian spin subflow operators.

Canonical spin kick and drift operators for composing TSPIN integrators.
"""

from .base import Ensemble, Operator
from .nhc import TSPINNoseHooverChainThermostatOp
from ..._validation import _validate_positive_real
from ...forces.properties import MAGNETIC_ENERGY, MAGNETIC_FORCES
from ...state import CanonicalSpinExtension, TSPINNHThermostatExtension


class TSPINDriftOp(Operator):
    """Advance canonical spin coordinates using their momenta."""
    planning_mode = "read_then_write"

    required_extensions = ("spin",)
    modifies = ("spin.spins",)

    def apply(self, state, context, dt):
        spin = state.get_extension("spin", required=True)
        active = spin.active_mask
        spin.spins[active] += (
            dt * spin.momenta[active] / spin.inertias[active, None]
        )


class TSPINKickOp(Operator):
    """Advance canonical spin momenta using magnetic forces."""
    planning_mode = "read_then_write"

    required_properties = (MAGNETIC_FORCES,)
    required_extensions = ("spin",)
    modifies = ("spin.momenta",)

    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        results = self.force_evaluator.compute(
            state, context, properties=[MAGNETIC_FORCES]
        )
        spin = state.get_extension("spin", required=True)
        active = spin.active_mask
        spin.momenta[active] += dt * results[MAGNETIC_FORCES][active]


class TSPINNVE(Ensemble):
    """Fixed-lattice NVE integrator for canonical Cartesian spins."""

    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (TSPINKickOp(force_evaluator), 0.5),
            (TSPINDriftOp(), 1.0),
            (TSPINKickOp(force_evaluator), 0.5),
        ]

    def validate_state(self, state):
        """Require canonical spin phase space matched to the fixed lattice."""
        super().validate_state(state)
        spin = state.get_extension("spin", required=True)
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError("TSPINNVE requires CanonicalSpinExtension")
        spin.validate_atom_count(state.N)

    def get_conserved_energy(self, state, context):
        """Return the canonical spin kinetic plus magnetic potential energy."""
        results = self.force_evaluator.compute(
            state, context, properties=[MAGNETIC_ENERGY]
        )
        spin = state.get_extension("spin", required=True)
        return spin.kinetic_energy + results[MAGNETIC_ENERGY]


class TSPINNVT(Ensemble):
    """Fixed-lattice NVT integrator for active canonical spin momenta."""

    def __init__(self, t_tau, force_evaluator, tchain=3, tloop=1):
        self.force_evaluator = force_evaluator
        thermostat = TSPINNoseHooverChainThermostatOp(
            t_tau,
            tchain=tchain,
            tloop=tloop,
        )
        self.op_list = [
            (thermostat, 0.5),
            (TSPINKickOp(force_evaluator), 0.5),
            (TSPINDriftOp(), 1.0),
            (TSPINKickOp(force_evaluator), 0.5),
            (thermostat, 0.5),
        ]

    def validate_context(self, context):
        """Require a finite, strictly positive static target temperature."""
        _validate_positive_real(context.target_temp, "target_temp")

    def validate_state(self, state):
        """Require active canonical spins and their compatible NHC state."""
        spin = state.get_extension("spin", required=True)
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError("TSPINNVT requires CanonicalSpinExtension")
        spin.validate_atom_count(state.N)
        if spin.degrees_of_freedom <= 0:
            raise ValueError("TSPINNVT requires active spin sites")
        super().validate_state(state)
        thermostat = state.get_extension(
            "tspin_nh_thermostat",
            required=True,
        )
        if not isinstance(thermostat, TSPINNHThermostatExtension):
            raise TypeError(
                "TSPINNVT requires TSPINNHThermostatExtension"
            )
        if thermostat.spin_dof != spin.degrees_of_freedom:
            raise ValueError(
                "TSPIN thermostat spin_dof does not match active spin state"
            )

    def get_conserved_energy(self, state, context):
        """Return spin physical energy plus spin NHC extended energy."""
        results = self.force_evaluator.compute(
            state,
            context,
            properties=[MAGNETIC_ENERGY],
        )
        spin = state.get_extension("spin", required=True)
        thermostat = state.get_extension(
            "tspin_nh_thermostat",
            required=True,
        )
        return (
            spin.kinetic_energy
            + results[MAGNETIC_ENERGY]
            + thermostat.get_thermostat_energy(state, context)
        )


_COMPILER_ORIGINALS = {
    cls: (cls.apply, cls.modifies, cls.required_properties, cls.required_extensions, cls.planning_mode)
    for cls in (TSPINDriftOp, TSPINKickOp)
}
